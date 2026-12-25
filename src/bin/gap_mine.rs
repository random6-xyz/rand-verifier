//! gap_mine: large-scale candidate miner for the verifier↔execution GAP axis.
//!
//! Generates or mutates programs (from bytecode corpora / the selftest
//! corpus / the weighted fuzz generator), runs the sanitizing runtime oracle
//! on every candidate in-process, and persists runtime-violating candidates
//! plus a manifest for the qemu guest kernel column (`tools/guest_replay.py`).
//!
//! With `--kernel host|qemu` (or `--kernel-first`) the funnel is reordered:
//! candidates are evaluated by the real kernel column first (batched over the
//! 9p share for qemu), and only kernel-ACCEPT programs get the mini-verifier
//! stats, full runtime input search and claim-oracle check. Kernel-REJECT
//! programs get a baseline-only runtime check and are recorded in
//! `precision-candidates.jsonl`; skipped kernel evaluations never produce
//! findings. Every kernel evaluation is written to `kernel.jsonl`.
//!
//! The guest kernel verdict is the authority for "kernel ACCEPT"; this tool
//! only screens candidates. Confirm with:
//!   python3 tools/guest_replay.py --share ... \
//!       --manifest <out>/candidates/manifest.jsonl \
//!       --programs <out>/candidates/programs --out <out>/kernel.jsonl

// The P2-2 summary literal (counters + by_status/by_signature/kpi) is deep
// enough to exceed serde_json::json!'s default macro recursion limit.
#![recursion_limit = "256"]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::{Duration, Instant};

use rand_verifier::diff::SideVerdict;
use rand_verifier::env::{
    BpfVerifierEnv, MapInfo, MapType, maps_to_sidecar_json, parse_nr_cpu_ids,
};
use rand_verifier::error::Verdict;
use rand_verifier::fuzz::generator::{GenConfig, Generator};
use rand_verifier::fuzz::insn_lib;
use rand_verifier::fuzz::mutator::Mutator;
use rand_verifier::fuzz::oracle::finding_status;
use rand_verifier::fuzz::prng::mix_seed;
use rand_verifier::fuzz::qemu::{
    QEMU_BATCH, QemuAskResult, QemuBatch, QemuJobMeta, read_guest_nr_cpus,
};
use rand_verifier::insn::{BpfInsn, decode_program, disassemble};
use rand_verifier::klog::{ReasonCategory, parse_verifier_claims};
use rand_verifier::krun::{
    KernelOutcome, LoadOptions, ProgFlags, drop_privileged_caps, load_with_kernel_maps_opts,
};
use rand_verifier::prog_type::ProgType;
use rand_verifier::runtime::claim::{ClaimCheckResult, check_claims_for_program};
use rand_verifier::runtime::input::{SearchConfig, SearchResult, search_runtime};
use rand_verifier::runtime::report::{
    Triage, claim_finding_signature, input_to_json, render_json_with_claim, render_text_with_claim,
    runtime_finding_signature,
};
use rand_verifier::runtime::{
    Confirmation, GapVerdict, KernelVerdict, RuntimeConfig, RuntimeStatus, TraceSummary,
    classify_gap,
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
    /// Cap on structured enumeration candidates collected per program.
    max_candidates: usize,
    fuzz_iters: usize,
    max_steps: usize,
    unpriv: bool,
    strict: bool,
    kernel: String,
    qemu_dir: Option<PathBuf>,
    kernel_first: bool,
    prog_flags: ProgFlags,
    selftest: Option<PathBuf>,
    corpus_dirs: Vec<PathBuf>,
    prog_type: ProgType,
    /// P2-2: persistent verdict hash cache (kernel-first funnel only),
    /// keyed by kernel tag, strict mode, prog_flags, prog type and the
    /// program bytes.
    verdict_cache: Option<PathBuf>,
    /// Kernel identity tag for the verdict cache (host default: uname -r;
    /// qemu requires an explicit tag or RV_QEMU_KERNEL_TAG).
    kernel_tag: Option<String>,
    /// P2-2: campaign-wide runtime input-search wall-clock budget in
    /// seconds (0 = unlimited). Past the budget, remaining candidates are
    /// downgraded deterministically to baseline-only search.
    search_budget_secs: f64,
    out_dir: PathBuf,
    progress: usize,
    stack_limit: usize,
    save_all: bool,
    all_selftest: bool,
    /// Modeled kernel `nr_cpu_ids` (#203): bounds the helper 8
    /// (`bpf_get_smp_processor_id`) return to `[0, nr_cpu_ids - 1]`.
    nr_cpu_ids: u32,
}

impl Args {
    fn strict_rules(&self) -> bool {
        self.unpriv || self.strict
    }

    fn kernel_first_effective(&self) -> bool {
        self.kernel_first || self.kernel != "none"
    }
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
       --max-candidates <n>   candidate-list cap per program (default 4096)\n\
       --fuzz-iters <n>       runtime search mutation budget (default 100)\n\
       --max-steps <n>        per-run instruction budget (default 1000000)\n\
       --stack-limit <n>      runtime stack frame limit (default 2048 for bpf-next JIT)\n\
       --nr-cpu-ids <n>       modeled kernel nr_cpu_ids for the helper 8\n\
                              (bpf_get_smp_processor_id) return range\n\
                              (default: RV_NR_CPU_IDS, else the qemu guest's\n\
                              recorded CPU count, else 1)\n\
       --unpriv               unprivileged runtime rules (default privileged)\n\
       --strict               alias of --unpriv for runtime/guest strict rules\n\
       --kernel none|host|qemu kernel verifier column (default none)\n\
       --qemu-dir <share>     9p share for --kernel qemu (job/, out/, guest-ready)\n\
       --kernel-first         reorder funnel: kernel column before runtime search\n\
       --flags <spec>         verifier prog_flags (none|rnd-hi32|state-freq|reg-invariants)\n\
       --verdict-cache <file> persistent kernel-verdict hash cache (JSONL;\n\
                              kernel-first only; cached rows skip the kernel\n\
                              column and claim-oracle log retrieval)\n\
       --kernel-tag <tag>     kernel identity tag for the verdict cache\n\
                              (host default: uname -r; qemu: required or\n\
                              RV_QEMU_KERNEL_TAG, else the cache is disabled)\n\
       --search-budget-secs <n> campaign-wide input-search budget; when\n\
                              exceeded, remaining candidates get baseline-\n\
                              only search (0 = unlimited, default)\n\
       --out-dir <dir>        output dir (default fuzz-out/gap-mine-<seed>)\n\
       --progress <n>         progress interval (default 1000)\n\
       --save-all             also save every decoded candidate + manifest_all.jsonl\n\
       --all-selftest         load every selftest row (not only ACCEPT) as mutation seed\n\
       -h, --help             show this help\n"
}

fn parse_args() -> Result<Args, String> {
    let argv: Vec<String> = env::args().skip(1).collect();
    parse_args_from(&argv)
}

fn parse_args_from(argv: &[String]) -> Result<Args, String> {
    let mut mode = "both".to_string();
    let mut seed = 1u64;
    let mut iters = 10_000usize;
    let mut min_len = 1usize;
    let mut max_len = 60usize;
    let mut idiom_ratio = 70u64;
    let mut max_mutations = 1usize;
    let mut max_enum = 64usize;
    let mut max_candidates = 4096usize;
    let mut fuzz_iters = 100usize;
    let mut max_steps = 1_000_000usize;
    let mut unpriv = false;
    let mut strict = false;
    let mut kernel = "none".to_string();
    let mut qemu_dir: Option<PathBuf> = None;
    let mut kernel_first = false;
    let mut prog_flags = ProgFlags::default();
    let mut selftest = None;
    let mut corpus_dirs = Vec::new();
    let mut prog_type = ProgType::SocketFilter;
    let mut out_dir: Option<PathBuf> = None;
    let mut progress = 1000usize;
    let mut stack_limit = 2048usize;
    let mut save_all = false;
    let mut all_selftest = false;
    let mut verdict_cache = None;
    let mut kernel_tag = None;
    let mut search_budget_secs = 0.0f64;
    let mut nr_cpu_ids: Option<u32> = None;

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
            "--max-candidates" => {
                max_candidates = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --max-candidates".to_string())?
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
            "--strict" => strict = true,
            "--kernel" => {
                let v = next(&mut i, arg)?;
                if !matches!(v.as_str(), "none" | "host" | "qemu") {
                    return Err(format!("unknown --kernel mode {v} (none|host|qemu)"));
                }
                kernel = v;
            }
            "--qemu-dir" => qemu_dir = Some(PathBuf::from(next(&mut i, arg)?)),
            "--kernel-first" => kernel_first = true,
            "--flags" => {
                let v = next(&mut i, arg)?;
                prog_flags = ProgFlags::parse(&v).ok_or_else(|| format!("invalid --flags {v}"))?;
            }
            "--selftest" => selftest = Some(PathBuf::from(next(&mut i, arg)?)),
            "--corpus-dir" => corpus_dirs.push(PathBuf::from(next(&mut i, arg)?)),
            "--prog-type" => {
                let v = next(&mut i, arg)?;
                prog_type = ProgType::parse(&v).ok_or_else(|| format!("unknown prog type {v}"))?;
            }
            "--verdict-cache" => verdict_cache = Some(PathBuf::from(next(&mut i, arg)?)),
            "--kernel-tag" => kernel_tag = Some(next(&mut i, arg)?),
            "--search-budget-secs" => {
                search_budget_secs = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --search-budget-secs".to_string())?;
                if search_budget_secs < 0.0 {
                    return Err("--search-budget-secs must be >= 0".to_string());
                }
            }
            "--nr-cpu-ids" => {
                let v = next(&mut i, arg)?;
                nr_cpu_ids = Some(
                    parse_nr_cpu_ids(&v)
                        .ok_or_else(|| format!("invalid --nr-cpu-ids {v} (expected >= 1)"))?,
                );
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
    if kernel_first && kernel == "none" {
        return Err("--kernel-first requires --kernel host|qemu".to_string());
    }
    let kernel_first_effective = kernel_first || kernel != "none";
    if verdict_cache.is_some() && !kernel_first_effective {
        return Err(
            "--verdict-cache requires the kernel-first funnel (--kernel host|qemu)".to_string(),
        );
    }
    // CPU count precedence (#203): explicit --nr-cpu-ids, then
    // RV_NR_CPU_IDS, then the qemu guest's recorded CPU count, else 1
    // (the campaign/kernel-column guest default).
    let nr_cpu_ids = nr_cpu_ids
        .or_else(|| {
            std::env::var("RV_NR_CPU_IDS")
                .ok()
                .and_then(|v| parse_nr_cpu_ids(&v))
        })
        .or_else(|| qemu_dir.as_deref().and_then(read_guest_nr_cpus))
        .unwrap_or(rand_verifier::env::DEFAULT_NR_CPU_IDS);
    Ok(Args {
        mode,
        seed,
        iters,
        min_len,
        max_len,
        idiom_ratio,
        max_mutations,
        max_enum,
        max_candidates,
        fuzz_iters,
        max_steps,
        unpriv,
        strict,
        kernel,
        qemu_dir,
        kernel_first,
        prog_flags,
        selftest,
        corpus_dirs,
        prog_type,
        verdict_cache,
        kernel_tag,
        search_budget_secs,
        out_dir: out_dir.unwrap_or_else(|| PathBuf::from(format!("fuzz-out/gap-mine-{seed}"))),
        progress,
        stack_limit,
        save_all,
        all_selftest,
        nr_cpu_ids,
    })
}

struct Seed {
    name: String,
    insns: Vec<BpfInsn>,
    prog_type: ProgType,
    maps: HashMap<u32, MapInfo>,
    maps_raw: Option<String>,
}

#[derive(Clone)]
struct Candidate {
    id: String,
    source_name: String,
    iter: usize,
    bytes: Vec<u8>,
    insns: Vec<BpfInsn>,
    prog_type: ProgType,
    maps: HashMap<u32, MapInfo>,
    maps_raw: Option<String>,
}

enum CandidateOutcome {
    Candidate(Candidate),
    MutateDropped,
    DecodeDropped,
}

/// The candidate's maps sidecar JSON: the seed's raw sidecar when it came
/// from a seed, otherwise a deterministic serialization of the GenMeta
/// map registry (#204).
fn candidate_maps_raw(cand: &Candidate) -> Option<String> {
    cand.maps_raw
        .clone()
        .or_else(|| (!cand.maps.is_empty()).then(|| maps_to_sidecar_json(&cand.maps)))
}

/// Write the finding directory's `maps.json` sidecar when the candidate
/// uses maps (#204).
fn write_finding_maps(dir: &Path, maps: &HashMap<u32, MapInfo>) {
    if !maps.is_empty() {
        let _ = fs::write(dir.join("maps.json"), maps_to_sidecar_json(maps));
    }
}

/// Sidecar candidates for a program path: `<path>.<ext>` and, when the
/// path ends in `.bin`, `<path-without-.bin>.<ext>` (the manifest-id
/// convention used by guest_replay and the selftest corpus).
fn sidecar_paths(path: &Path, ext: &str) -> Vec<PathBuf> {
    let mut out = vec![PathBuf::from(format!("{}.{ext}", path.display()))];
    let text = path.to_string_lossy();
    if let Some(base) = text.strip_suffix(".bin") {
        let alt = PathBuf::from(format!("{base}.{ext}"));
        if !out.contains(&alt) {
            out.push(alt);
        }
    }
    out
}

fn load_maps_sidecar(path: &Path) -> (HashMap<u32, MapInfo>, Option<String>) {
    for sidecar in sidecar_paths(path, "maps") {
        let Ok(text) = fs::read_to_string(&sidecar) else {
            continue;
        };
        if let Ok(entries) = serde_json::from_str::<HashMap<String, MapInfo>>(&text) {
            let mut maps = HashMap::new();
            for (fd, info) in entries {
                if let Ok(fd) = fd.parse::<u32>() {
                    maps.insert(fd, info);
                }
            }
            return (maps, Some(text));
        }
    }
    (HashMap::new(), None)
}

fn load_prog_type_sidecar(path: &Path) -> Option<ProgType> {
    for sidecar in sidecar_paths(path, "progtype") {
        if let Ok(text) = fs::read_to_string(&sidecar)
            && let Some(ty) = ProgType::parse(text.trim())
        {
            return Some(ty);
        }
    }
    None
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
            .or_else(|| load_prog_type_sidecar(&path))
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
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        if name.ends_with(".maps")
            || name.ends_with(".json")
            || name.ends_with(".progtype")
            || name.ends_with(".flags")
            || name.ends_with(".dump")
            || name.ends_with(".log")
        {
            continue;
        }
        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        let Ok(insns) = decode_program(&bytes) else {
            continue;
        };
        let prog_type = load_prog_type_sidecar(&path).unwrap_or(default_type);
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

/// Mini prefilter with the candidate's map registry and program type
/// registered (#204): map-using programs must be judged against the same
/// map metadata the kernel and runtime columns receive.
fn mini_accepts(cand: &Candidate, nr_cpu_ids: u32) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut env = BpfVerifierEnv::new();
        for (fd, info) in &cand.maps {
            env.register_map(*fd, *info);
        }
        env.set_prog_type(cand.prog_type);
        env.set_nr_cpu_ids(nr_cpu_ids);
        env.setup_prog_bytes(&cand.bytes).is_ok() && matches!(env.verify(), Ok(Verdict::Safe))
    }))
    .unwrap_or(false)
}

fn prog_flags_spec(flags: ProgFlags) -> String {
    let names = flags.names();
    if names.is_empty() {
        "none".to_string()
    } else {
        names.join(",")
    }
}

fn qemu_job_name(id: &str, idx: usize, used: &mut HashSet<String>) -> String {
    let mut base: String = id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if base.is_empty() {
        base = format!("job{idx}");
    }
    let mut name = base.clone();
    let mut n = 1usize;
    while !used.insert(name.clone()) {
        name = format!("{base}-{n}");
        n += 1;
    }
    name
}

fn check_qemu_share(dir: Option<&Path>) -> Result<(), String> {
    let Some(dir) = dir else {
        return Err(
            "--kernel qemu requires --qemu-dir <share> (run tools/qemu-share.sh and tools/qemu-boot.sh)"
                .to_string(),
        );
    };
    if !dir.is_dir() {
        return Err(format!(
            "qemu share directory not found: {} (run tools/qemu-share.sh)",
            dir.display()
        ));
    }
    let job = dir.join("job");
    let out = dir.join("out");
    if !job.is_dir() {
        return Err(format!(
            "qemu share missing job/ under {} (run tools/qemu-share.sh)",
            dir.display()
        ));
    }
    if !out.is_dir() {
        return Err(format!(
            "qemu share missing out/ under {} (run tools/qemu-share.sh)",
            dir.display()
        ));
    }
    let ready = dir.join("guest-ready");
    if !ready.is_file() {
        return Err(format!(
            "qemu guest not ready: {} missing (run tools/qemu-boot.sh)",
            ready.display()
        ));
    }
    Ok(())
}

fn make_candidate(
    args: &Args,
    seeds: &[Seed],
    iter: usize,
    gen_cfg: &GenConfig,
) -> CandidateOutcome {
    let use_gen = match args.mode.as_str() {
        "gen" => true,
        "mutate" => false,
        _ => iter.is_multiple_of(2),
    };
    if use_gen {
        let mut generator = Generator::new(mix_seed(args.seed, iter as u64));
        let (insns, meta) = generator.gen_mixed_program_with_meta(gen_cfg, args.idiom_ratio);
        let bytes: Vec<u8> = insns.iter().flat_map(insn_lib::encode).collect();
        let Ok(decoded) = decode_program(&bytes) else {
            return CandidateOutcome::DecodeDropped;
        };
        CandidateOutcome::Candidate(Candidate {
            id: format!("gen-{}-{}", args.seed, iter),
            source_name: format!("gen-{}", iter),
            iter,
            bytes,
            insns: decoded,
            prog_type: args.prog_type,
            maps: meta.map_registry(),
            maps_raw: meta.maps_sidecar_json(),
        })
    } else {
        let rng = mix_seed(args.seed ^ 0xA5A5_5A5A, iter as u64);
        let idx = (rng % seeds.len() as u64) as usize;
        let other_idx =
            (mix_seed(args.seed ^ 0x1234_5678, iter as u64) % seeds.len() as u64) as usize;
        let seed = &seeds[idx];
        let other = &seeds[other_idx];
        let rounds = if args.max_mutations <= 1 {
            1
        } else {
            1 + ((mix_seed(args.seed ^ 0x7777, iter as u64) % args.max_mutations as u64) as usize)
        };
        let mut cur = seed.insns.clone();
        for r in 0..rounds {
            let mut mutator =
                Mutator::new(mix_seed(args.seed ^ 0x5BD1_E995, (iter * 64 + r) as u64));
            match mutator.try_mutate(&cur, Some(&other.insns)) {
                Some(next) => cur = next,
                None => return CandidateOutcome::MutateDropped,
            }
        }
        let bytes: Vec<u8> = cur.iter().flat_map(insn_lib::encode).collect();
        let Ok(decoded) = decode_program(&bytes) else {
            return CandidateOutcome::MutateDropped;
        };
        CandidateOutcome::Candidate(Candidate {
            id: format!("mut-{}-{}", args.seed, iter),
            source_name: format!("{}-m{}", seed.name, iter),
            iter,
            bytes,
            insns: decoded,
            prog_type: seed.prog_type,
            maps: seed.maps.clone(),
            maps_raw: seed.maps_raw.clone(),
        })
    }
}

#[derive(Clone)]
struct KernelRow {
    verdict: KernelVerdict,
    message: Option<String>,
    insn_idx: Option<u32>,
    errno: Option<i32>,
    log: Option<String>,
}

fn nonempty_log(log: Option<String>) -> Option<String> {
    log.filter(|l| !l.trim().is_empty())
}

fn kernel_row_from_host(outcome: KernelOutcome, log: String) -> KernelRow {
    let log = nonempty_log(Some(log));
    match outcome {
        KernelOutcome::Accept => KernelRow {
            verdict: KernelVerdict::Accept,
            message: None,
            insn_idx: None,
            errno: None,
            log,
        },
        KernelOutcome::Reject {
            insn_idx,
            message,
            category: _,
        } => KernelRow {
            verdict: KernelVerdict::Reject,
            message: Some(message),
            insn_idx: Some(insn_idx),
            errno: None,
            log,
        },
        KernelOutcome::Privilege => KernelRow {
            verdict: KernelVerdict::Skipped,
            message: Some("EPERM (privilege)".to_string()),
            insn_idx: None,
            errno: None,
            log: None,
        },
        KernelOutcome::NoErrorLine { errno } => KernelRow {
            verdict: KernelVerdict::Skipped,
            message: Some(format!("errno {errno} (no verifier log line)")),
            insn_idx: None,
            errno: Some(errno),
            log: None,
        },
        KernelOutcome::InvalidProgram => KernelRow {
            verdict: KernelVerdict::Skipped,
            message: Some("invalid program".to_string()),
            insn_idx: None,
            errno: None,
            log: None,
        },
    }
}

fn kernel_row_from_qemu(res: QemuAskResult) -> KernelRow {
    match res.verdict {
        SideVerdict::Accept => KernelRow {
            verdict: KernelVerdict::Accept,
            message: res.message,
            insn_idx: None,
            errno: None,
            log: nonempty_log(res.log),
        },
        SideVerdict::Reject { category: _ } => KernelRow {
            verdict: KernelVerdict::Reject,
            message: Some(
                res.message
                    .unwrap_or_else(|| "rejected by guest kernel".to_string()),
            ),
            insn_idx: res.insn_idx,
            errno: None,
            log: nonempty_log(res.log),
        },
        SideVerdict::Skipped => KernelRow {
            verdict: KernelVerdict::Skipped,
            message: Some(res.message.unwrap_or_else(|| "qemu: skipped".to_string())),
            insn_idx: None,
            errno: None,
            log: None,
        },
    }
}

fn kernel_display_message(row: &KernelRow) -> Option<String> {
    match row.verdict {
        KernelVerdict::Accept => row.message.clone(),
        KernelVerdict::Reject => match (&row.message, row.insn_idx) {
            (Some(m), Some(idx)) => Some(format!("insn {idx}: {m}")),
            (Some(m), None) => Some(m.clone()),
            (None, Some(idx)) => Some(format!("insn {idx}")),
            (None, None) => Some("rejected by kernel".to_string()),
        },
        KernelVerdict::Skipped => row.message.clone(),
    }
}

fn kernel_json_row(
    cand: &Candidate,
    krow: &KernelRow,
    strict: bool,
    prog_flags: ProgFlags,
    nr_cpu_ids: u32,
) -> String {
    let verdict = match krow.verdict {
        KernelVerdict::Accept => "ACCEPT",
        KernelVerdict::Reject => "REJECT",
        KernelVerdict::Skipped => "SKIPPED",
    };
    serde_json::json!({
        "id": cand.id.as_str(),
        "verdict": verdict,
        "message": krow.message.as_deref(),
        "insn_idx": krow.insn_idx,
        "errno": krow.errno,
        "prog_type": cand.prog_type.name(),
        "caps": if strict { "strict" } else { "privileged" },
        "strict": strict,
        "prog_flags": prog_flags.bits(),
        "prog_flags_names": prog_flags.names(),
        "source": cand.source_name.as_str(),
        "nr_cpu_ids": nr_cpu_ids,
    })
    .to_string()
}

#[allow(clippy::too_many_arguments)]
fn manifest_row_json(
    cand: &Candidate,
    krow: &KernelRow,
    mini_accept: Option<bool>,
    class: Option<&str>,
    root_cause: Option<&str>,
    claim_mismatch: bool,
    prog_flags: ProgFlags,
    status: Option<&str>,
    signature: Option<&str>,
) -> String {
    let verdict = match krow.verdict {
        KernelVerdict::Accept => "ACCEPT",
        KernelVerdict::Reject => "REJECT",
        KernelVerdict::Skipped => "SKIPPED",
    };
    let mut obj = serde_json::json!({
        "id": cand.id.as_str(),
        "name": cand.source_name.as_str(),
        "prog_type": cand.prog_type.name(),
        "expected": serde_json::Value::Null,
        "source": "gap_mine",
        "verdict": verdict,
        "kernel_message": krow.message.as_deref(),
        "kernel_insn_idx": krow.insn_idx,
        "prog_flags": prog_flags_spec(prog_flags),
    });
    if let Some(map) = obj.as_object_mut() {
        if let Some(m) = mini_accept {
            map.insert("mini_accept".to_string(), serde_json::Value::Bool(m));
        }
        if let Some(c) = class {
            map.insert(
                "class".to_string(),
                serde_json::Value::String(c.to_string()),
            );
        }
        if let Some(r) = root_cause {
            map.insert(
                "root_cause".to_string(),
                serde_json::Value::String(r.to_string()),
            );
        }
        if claim_mismatch {
            map.insert("claim_mismatch".to_string(), serde_json::Value::Bool(true));
        }
        if let Some(status) = status {
            map.insert(
                "status".to_string(),
                serde_json::Value::String(status.to_string()),
            );
        }
        if let Some(signature) = signature {
            map.insert(
                "signature".to_string(),
                serde_json::Value::String(signature.to_string()),
            );
        }
        if !cand.maps.is_empty() {
            let sorted: BTreeMap<String, MapInfo> = cand
                .maps
                .iter()
                .map(|(fd, info)| (fd.to_string(), *info))
                .collect();
            if let Ok(value) = serde_json::to_value(sorted) {
                map.insert("maps".to_string(), value);
            }
        }
    }
    obj.to_string()
}

fn precision_row_json(cand: &Candidate, krow: &KernelRow) -> String {
    serde_json::json!({
        "id": cand.id.as_str(),
        "kernel_message": krow.message.as_deref(),
        "insn_idx": krow.insn_idx,
        "prog_type": cand.prog_type.name(),
        "source": cand.source_name.as_str(),
    })
    .to_string()
}

fn claim_check_for(log: &str, result: &SearchResult, prog: &[u8]) -> Option<ClaimCheckResult> {
    if log.trim().is_empty() {
        return None;
    }
    let claims = parse_verifier_claims(log);
    if claims.truncated_or_incomplete {
        return None;
    }
    // The decoded program lets the oracle drop branch-line post-states whose
    // successor the trace cannot identify (offset==0 branches).
    let insns = crate::decode_program(prog).ok();
    Some(check_claims_for_program(
        &claims,
        &result.outcome.trace,
        insns.as_deref(),
    ))
}

// ── P2-2: persistent kernel-verdict hash cache ────────────────────────────
//
// Same contract as the gap_campaign cache (the binaries deliberately keep
// their own copy of the funnel plumbing): the key hashes the full verdict
// context — kernel tag, strict mode, prog_flags, prog type and the program
// bytes — and only trustworthy ACCEPT/REJECT verdicts are cached. Cached
// rows carry no verifier log, so claim-oracle checking needs a fresh ask.

#[derive(Clone)]
struct VerdictCacheRow {
    kernel_tag: String,
    strict: bool,
    prog_flags: u32,
    prog_type: String,
    /// The modeled kernel `nr_cpu_ids` (#203): the kernel verdict of
    /// `bpf_get_smp_processor_id` programs depends on the guest CPU
    /// count, so it is part of the cache identity.
    nr_cpu_ids: u32,
    verdict: KernelVerdict,
    message: Option<String>,
    insn_idx: Option<u32>,
}

struct VerdictCache {
    path: PathBuf,
    kernel_tag: String,
    entries: HashMap<u64, VerdictCacheRow>,
    hits: usize,
}

fn fnv1a(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= b as u64;
        *hash = hash.wrapping_mul(0x100_0000_01b3);
    }
}

/// Hash the candidate map registry into the verdict key (#204): the
/// kernel verdict depends on map types/sizes, so identical bytes with a
/// different maps sidecar must not reuse a cached verdict. An empty
/// registry contributes nothing, keeping non-map keys unchanged.
fn hash_maps(hash: &mut u64, maps: &HashMap<u32, MapInfo>) {
    let mut entries: Vec<(&u32, &MapInfo)> = maps.iter().collect();
    entries.sort_by_key(|(fd, _)| **fd);
    for (fd, info) in entries {
        fnv1a(hash, &fd.to_le_bytes());
        fnv1a(
            hash,
            &[match info.map_type {
                MapType::Array => 0u8,
                MapType::Ringbuf => 1u8,
            }],
        );
        fnv1a(hash, &info.key_size.to_le_bytes());
        fnv1a(hash, &info.value_size.to_le_bytes());
        fnv1a(hash, &info.max_entries.to_le_bytes());
    }
}

fn verdict_cache_key(
    kernel_tag: &str,
    strict: bool,
    prog_flags: u32,
    prog_type: &str,
    nr_cpu_ids: u32,
    maps: &HashMap<u32, MapInfo>,
    bytes: &[u8],
) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    fnv1a(&mut hash, kernel_tag.as_bytes());
    fnv1a(&mut hash, &[0]);
    fnv1a(&mut hash, &[strict as u8]);
    fnv1a(&mut hash, &prog_flags.to_le_bytes());
    fnv1a(&mut hash, prog_type.as_bytes());
    fnv1a(&mut hash, &nr_cpu_ids.to_le_bytes());
    hash_maps(&mut hash, maps);
    fnv1a(&mut hash, &[0]);
    fnv1a(&mut hash, bytes);
    hash
}

/// Host loads key on the running kernel's uname release; qemu guests have
/// no host-side identity, so an explicit `--kernel-tag` (or
/// `RV_QEMU_KERNEL_TAG`) is required — without one the cache is disabled
/// rather than silently shared across kernels.
fn resolve_kernel_tag(args: &Args) -> Option<String> {
    if let Some(tag) = &args.kernel_tag {
        return Some(tag.clone());
    }
    if args.kernel == "host" {
        let mut uts: libc::utsname = unsafe { std::mem::zeroed() };
        let release = unsafe { libc::uname(&mut uts) };
        if release != 0 {
            return Some("unknown".to_string());
        }
        let bytes = uts
            .release
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| c as u8)
            .collect::<Vec<u8>>();
        return Some(String::from_utf8_lossy(&bytes).into_owned());
    }
    match std::env::var("RV_QEMU_KERNEL_TAG") {
        Ok(tag) if !tag.trim().is_empty() => Some(tag),
        _ => None,
    }
}

impl VerdictCache {
    fn load(path: &Path, kernel_tag: &str) -> Self {
        let mut entries = HashMap::new();
        if let Ok(text) = fs::read_to_string(path) {
            for (lineno, line) in text.lines().enumerate() {
                if line.trim().is_empty() {
                    continue;
                }
                let row: serde_json::Value = match serde_json::from_str(line) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!(
                            "gap_mine: verdict cache {}: line {}: skipped ({e})",
                            path.display(),
                            lineno + 1
                        );
                        continue;
                    }
                };
                let verdict = match row.get("verdict").and_then(|v| v.as_str()) {
                    Some("ACCEPT") => KernelVerdict::Accept,
                    Some("REJECT") => KernelVerdict::Reject,
                    _ => continue,
                };
                let (Some(key), Some(tag), Some(prog_type)) = (
                    row.get("key").and_then(|v| v.as_str()),
                    row.get("kernel_tag").and_then(|v| v.as_str()),
                    row.get("prog_type").and_then(|v| v.as_str()),
                ) else {
                    continue;
                };
                let Some(key) = u64::from_str_radix(key.trim_start_matches("0x"), 16).ok() else {
                    continue;
                };
                let get_u32 =
                    |name: &str| row.get(name).and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                entries.insert(
                    key,
                    VerdictCacheRow {
                        kernel_tag: tag.to_string(),
                        strict: row.get("strict").and_then(|v| v.as_bool()).unwrap_or(false),
                        prog_flags: get_u32("prog_flags"),
                        prog_type: prog_type.to_string(),
                        nr_cpu_ids: get_u32("nr_cpu_ids").max(1),
                        verdict,
                        message: row
                            .get("message")
                            .and_then(|v| v.as_str())
                            .map(str::to_string),
                        insn_idx: row
                            .get("insn_idx")
                            .and_then(|v| v.as_u64())
                            .map(|v| v as u32),
                    },
                );
            }
        }
        Self {
            path: path.to_path_buf(),
            kernel_tag: kernel_tag.to_string(),
            entries,
            hits: 0,
        }
    }

    fn lookup(
        &mut self,
        strict: bool,
        prog_flags: u32,
        prog_type: &str,
        nr_cpu_ids: u32,
        maps: &HashMap<u32, MapInfo>,
        bytes: &[u8],
    ) -> Option<KernelRow> {
        let key = verdict_cache_key(
            &self.kernel_tag,
            strict,
            prog_flags,
            prog_type,
            nr_cpu_ids,
            maps,
            bytes,
        );
        let row = self.entries.get(&key)?;
        if row.kernel_tag != self.kernel_tag
            || row.strict != strict
            || row.prog_flags != prog_flags
            || row.prog_type != prog_type
            || row.nr_cpu_ids != nr_cpu_ids
        {
            return None;
        }
        self.hits += 1;
        Some(KernelRow {
            verdict: row.verdict,
            message: row.message.clone(),
            insn_idx: row.insn_idx,
            errno: None,
            log: None,
        })
    }

    fn insert(
        &mut self,
        strict: bool,
        prog_flags: u32,
        nr_cpu_ids: u32,
        cand: &Candidate,
        row: &KernelRow,
    ) {
        if !matches!(row.verdict, KernelVerdict::Accept | KernelVerdict::Reject) {
            return;
        }
        let key = verdict_cache_key(
            &self.kernel_tag,
            strict,
            prog_flags,
            cand.prog_type.name(),
            nr_cpu_ids,
            &cand.maps,
            &cand.bytes,
        );
        self.entries.insert(
            key,
            VerdictCacheRow {
                kernel_tag: self.kernel_tag.clone(),
                strict,
                prog_flags,
                prog_type: cand.prog_type.name().to_string(),
                nr_cpu_ids,
                verdict: row.verdict,
                message: row.message.clone(),
                insn_idx: row.insn_idx,
            },
        );
    }

    fn save(&self) {
        let mut keys: Vec<&u64> = self.entries.keys().collect();
        keys.sort();
        let mut out = String::new();
        for key in keys {
            let row = &self.entries[key];
            let verdict = match row.verdict {
                KernelVerdict::Accept => "ACCEPT",
                KernelVerdict::Reject => "REJECT",
                KernelVerdict::Skipped => continue,
            };
            out.push_str(
                &serde_json::json!({
                    "key": format!("{key:#x}"),
                    "kernel_tag": row.kernel_tag,
                    "strict": row.strict,
                    "prog_flags": row.prog_flags,
                    "prog_type": row.prog_type,
                    "nr_cpu_ids": row.nr_cpu_ids,
                    "verdict": verdict,
                    "message": row.message,
                    "insn_idx": row.insn_idx,
                })
                .to_string(),
            );
            out.push('\n');
        }
        if let Err(e) = fs::write(&self.path, out) {
            eprintln!(
                "gap_mine: cannot write verdict cache {}: {e}",
                self.path.display()
            );
        }
    }
}

fn open_verdict_cache(args: &Args) -> Option<VerdictCache> {
    let path = args.verdict_cache.as_ref()?;
    let tag = match resolve_kernel_tag(args) {
        Some(tag) => tag,
        None => {
            eprintln!(
                "gap_mine: --verdict-cache disabled: --kernel qemu needs --kernel-tag \
                 (or RV_QEMU_KERNEL_TAG) so cached verdicts stay kernel-pinned"
            );
            return None;
        }
    };
    Some(VerdictCache::load(path, &tag))
}

/// The P2-2 signature of one funnel candidate (runtime violation or claim
/// mismatch), for the `by_signature` triage view.
fn finding_signature_of(
    result: &SearchResult,
    claim: Option<&ClaimCheckResult>,
    kernel_message: Option<&str>,
) -> Option<String> {
    if let Some(v) = result.violation() {
        return Some(runtime_finding_signature(v, kernel_message));
    }
    claim
        .and_then(ClaimCheckResult::first_violation)
        .map(|v| claim_finding_signature(v, kernel_message))
}

/// Map a kernel row onto the oracle's `SideVerdict` axis (P2-2 status model).
fn row_side(row: &KernelRow) -> SideVerdict {
    match row.verdict {
        KernelVerdict::Accept => SideVerdict::Accept,
        KernelVerdict::Reject => SideVerdict::Reject {
            category: ReasonCategory::Other,
        },
        KernelVerdict::Skipped => SideVerdict::Skipped,
    }
}

/// Filter-safe ratio for the KPI block (`None` when the denominator is 0).
fn ratio(part: usize, total: usize) -> Option<f64> {
    if total == 0 {
        None
    } else {
        Some(part as f64 / total as f64)
    }
}

struct FunnelState<'a> {
    args: &'a Args,
    strict: bool,
    findings_dir: &'a Path,
    cand_progs: &'a Path,
    manifest_path: &'a Path,
    kernel_jsonl_path: &'a Path,
    precision_path: &'a Path,
    manifest: String,
    kernel_jsonl: String,
    precision_jsonl: String,
    seen: HashMap<Vec<u8>, usize>,
    qemu: Option<QemuBatch>,
    qemu_batches: usize,
    verdict_cache: Option<VerdictCache>,

    programs_evaluated: usize,
    decoded: usize,
    mutate_dropped: usize,
    deduped: usize,
    violations: usize,
    kernel_accept: usize,
    kernel_reject: usize,
    kernel_skipped: usize,
    kernel_accept_violations: usize,
    kernel_accept_no_gap: usize,
    kernel_accept_unsupported: usize,
    kernel_accept_inconclusive: usize,
    kernel_reject_runtime_safe: usize,
    kernel_reject_runtime_violation: usize,
    kernel_reject_baseline_skipped: usize,
    mini_accepted: usize,
    mini_rejected: usize,
    mini_rejected_kernel_accept: usize,
    mini_accept_violations: usize,
    claim_mismatch: usize,
    by_class: BTreeMap<String, usize>,
    by_cause: BTreeMap<String, usize>,
    by_prog_type: BTreeMap<String, usize>,
    /// P2-2 finding status model counts (`FindingStatus::name()`).
    by_status: BTreeMap<String, usize>,
    /// P2-2 finding signatures with per-signature variant counts.
    by_signature: BTreeMap<String, usize>,
    /// KPI feature coverage: runtime input channels and helper ids observed.
    feature_channels: BTreeSet<String>,
    feature_helpers: BTreeSet<i32>,
    /// Total wall-clock seconds spent in the runtime input search.
    input_search_secs: f64,
    /// Deterministic executions performed across the funnel.
    inputs_tried: usize,
    search_budget_exhausted: usize,
    /// Candidates carrying generator map metadata (GenMeta, #204).
    map_candidates: usize,
    start: Instant,
}

impl<'a> FunnelState<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        args: &'a Args,
        strict: bool,
        findings_dir: &'a Path,
        cand_progs: &'a Path,
        manifest_path: &'a Path,
        kernel_jsonl_path: &'a Path,
        precision_path: &'a Path,
    ) -> Self {
        let qemu = if args.kernel == "qemu" {
            Some(QemuBatch::new(
                args.qemu_dir.clone().unwrap_or_default(),
                strict,
            ))
        } else {
            None
        };
        Self {
            args,
            strict,
            findings_dir,
            cand_progs,
            manifest_path,
            kernel_jsonl_path,
            precision_path,
            manifest: String::new(),
            kernel_jsonl: String::new(),
            precision_jsonl: String::new(),
            seen: HashMap::new(),
            qemu,
            qemu_batches: 0,
            verdict_cache: open_verdict_cache(args),
            programs_evaluated: 0,
            decoded: 0,
            mutate_dropped: 0,
            deduped: 0,
            violations: 0,
            kernel_accept: 0,
            kernel_reject: 0,
            kernel_skipped: 0,
            kernel_accept_violations: 0,
            kernel_accept_no_gap: 0,
            kernel_accept_unsupported: 0,
            kernel_accept_inconclusive: 0,
            kernel_reject_runtime_safe: 0,
            kernel_reject_runtime_violation: 0,
            kernel_reject_baseline_skipped: 0,
            mini_accepted: 0,
            mini_rejected: 0,
            mini_rejected_kernel_accept: 0,
            mini_accept_violations: 0,
            claim_mismatch: 0,
            by_class: BTreeMap::new(),
            by_cause: BTreeMap::new(),
            by_prog_type: BTreeMap::new(),
            by_status: BTreeMap::new(),
            by_signature: BTreeMap::new(),
            feature_channels: BTreeSet::new(),
            feature_helpers: BTreeSet::new(),
            input_search_secs: 0.0,
            inputs_tried: 0,
            search_budget_exhausted: 0,
            map_candidates: 0,
            start: Instant::now(),
        }
    }

    /// P2-2 budget scheduling: past the campaign-wide wall-clock budget,
    /// remaining candidates get a deterministic baseline-only search.
    fn budget_exhausted(&self) -> bool {
        self.args.search_budget_secs > 0.0 && self.input_search_secs >= self.args.search_budget_secs
    }

    fn baseline_search(&self, cand: &Candidate) -> SearchConfig {
        SearchConfig {
            max_enum_inputs: 0,
            fuzz_iters: 0,
            concolic: false,
            max_smt_queries: 0,
            ..self.search_config(cand)
        }
    }

    /// Remaining campaign-wide search budget as a per-search wall-clock
    /// budget (`None` when the budget is unlimited). Passed into
    /// `search_runtime` so a single large candidate list or slow candidate
    /// cannot overrun the campaign budget.
    fn remaining_search_budget(&self) -> Option<Duration> {
        if self.args.search_budget_secs <= 0.0 {
            return None;
        }
        let remaining = self.args.search_budget_secs - self.input_search_secs;
        Some(Duration::from_secs_f64(remaining.max(0.0)))
    }

    fn budgeted_search_config(&self, cand: &Candidate) -> SearchConfig {
        let mut cfg = self.search_config(cand);
        cfg.time_budget = self.remaining_search_budget();
        cfg
    }

    fn note_features(&mut self, trace: &TraceSummary) {
        if !trace.ctx_reads.is_empty() {
            self.feature_channels.insert("ctx".to_string());
        }
        if !trace.map_accesses.is_empty() {
            self.feature_channels.insert("map".to_string());
        }
        if !trace.packet_accesses.is_empty() {
            self.feature_channels.insert("packet".to_string());
        }
        for (_, id) in &trace.helper_calls {
            self.feature_channels.insert("helper".to_string());
            self.feature_helpers.insert(*id);
        }
    }

    fn bump_status(&mut self, status: &str) {
        *self.by_status.entry(status.to_string()).or_insert(0) += 1;
    }

    fn bump_signature(&mut self, signature: &str) {
        *self.by_signature.entry(signature.to_string()).or_insert(0) += 1;
    }

    fn cached_row(&mut self, cand: &Candidate) -> Option<KernelRow> {
        let strict = self.strict;
        let flags = self.args.prog_flags.bits();
        let nr_cpu_ids = self.args.nr_cpu_ids;
        let cache = self.verdict_cache.as_mut()?;
        cache.lookup(
            strict,
            flags,
            cand.prog_type.name(),
            nr_cpu_ids,
            &cand.maps,
            &cand.bytes,
        )
    }

    fn cache_row(&mut self, cand: &Candidate, row: &KernelRow) {
        let strict = self.strict;
        let flags = self.args.prog_flags.bits();
        let nr_cpu_ids = self.args.nr_cpu_ids;
        if let Some(cache) = self.verdict_cache.as_mut() {
            cache.insert(strict, flags, nr_cpu_ids, cand, row);
        }
    }

    fn runtime_config(&self, cand: &Candidate, record_register_values: bool) -> RuntimeConfig {
        RuntimeConfig {
            prog_type: cand.prog_type,
            maps: cand.maps.clone(),
            max_steps: self.args.max_steps,
            privileged: !self.strict,
            stack_limit: self.args.stack_limit,
            record_register_values,
            nr_cpu_ids: self.args.nr_cpu_ids,
            ..RuntimeConfig::default()
        }
    }

    fn search_config(&self, cand: &Candidate) -> SearchConfig {
        SearchConfig {
            max_enum_inputs: self.args.max_enum,
            max_candidates: self.args.max_candidates,
            fuzz_iters: self.args.fuzz_iters,
            seed: mix_seed(self.args.seed ^ 0x9E37_79B9_7F4A_7C15, cand.iter as u64),
            ..SearchConfig::default()
        }
    }

    fn save_candidate(&self, cand: &Candidate) {
        let _ = fs::write(
            self.cand_progs.join(format!("{}.bin", cand.id)),
            &cand.bytes,
        );
        if let Some(maps_raw) = candidate_maps_raw(cand) {
            let _ = fs::write(self.cand_progs.join(format!("{}.maps", cand.id)), maps_raw);
        }
        let _ = fs::write(
            self.cand_progs.join(format!("{}.progtype", cand.id)),
            cand.prog_type.name(),
        );
        if self.args.prog_flags.bits() != 0 {
            let _ = fs::write(
                self.cand_progs.join(format!("{}.flags", cand.id)),
                prog_flags_spec(self.args.prog_flags),
            );
        }
    }

    fn process_batch(&mut self, batch: Vec<Candidate>) {
        if batch.is_empty() {
            return;
        }
        // P2-2 verdict hash cache: cached rows never reach the kernel
        // column; the remaining jobs keep their batch order.
        let mut rows: Vec<Option<KernelRow>> = vec![None; batch.len()];
        let mut ask: Vec<usize> = Vec::new();
        for (idx, cand) in batch.iter().enumerate() {
            match self.cached_row(cand) {
                Some(row) => rows[idx] = Some(row),
                None => ask.push(idx),
            }
        }
        let ask_batch: Vec<Candidate> = ask.iter().map(|&idx| batch[idx].clone()).collect();
        let asked_rows: Vec<KernelRow> = if ask_batch.is_empty() {
            Vec::new()
        } else if self.qemu.is_some() {
            let mut used = HashSet::new();
            let jobs: Vec<(String, Vec<u8>, QemuJobMeta)> = ask_batch
                .iter()
                .enumerate()
                .map(|(idx, cand)| {
                    let name = qemu_job_name(&cand.id, idx, &mut used);
                    let meta = QemuJobMeta {
                        maps: candidate_maps_raw(cand).map(String::into_bytes),
                        prog_type: Some(cand.prog_type.name().to_string()),
                        prog_flags: Some(prog_flags_spec(self.args.prog_flags)),
                        ..Default::default()
                    };
                    (name, cand.bytes.clone(), meta)
                })
                .collect();
            self.qemu_batches += 1;
            let results = match self.qemu.as_mut() {
                Some(q) => match q.ask_batch(&jobs, true) {
                    Ok(results) => results,
                    Err(e) => {
                        eprintln!("gap_mine: qemu batch error: {e}");
                        Vec::new()
                    }
                },
                None => Vec::new(),
            };
            (0..ask_batch.len())
                .map(|idx| match results.get(idx) {
                    Some(res) => kernel_row_from_qemu(res.clone()),
                    None => KernelRow {
                        verdict: KernelVerdict::Skipped,
                        message: Some("qemu: missing batch result".to_string()),
                        insn_idx: None,
                        errno: None,
                        log: None,
                    },
                })
                .collect()
        } else {
            ask_batch
                .iter()
                .map(|cand| {
                    let opts = LoadOptions {
                        log_level: 2,
                        prog_type: cand.prog_type.id(),
                        prog_flags: self.args.prog_flags,
                        expected_attach_type: None,
                    };
                    let (outcome, log) = load_with_kernel_maps_opts(&cand.bytes, &cand.maps, opts);
                    kernel_row_from_host(outcome, log)
                })
                .collect()
        };
        for (slot, row) in ask.iter().zip(asked_rows) {
            self.cache_row(&batch[*slot], &row);
            rows[*slot] = Some(row);
        }
        for (cand, row) in batch.into_iter().zip(rows) {
            if let Some(row) = row {
                self.handle_candidate(cand, row);
            }
        }
    }

    fn handle_candidate(&mut self, cand: Candidate, row: KernelRow) {
        self.programs_evaluated += 1;
        if !cand.maps.is_empty() {
            self.map_candidates += 1;
        }
        self.save_candidate(&cand);

        match row.verdict {
            KernelVerdict::Accept => {
                self.kernel_accept += 1;
                self.kernel_jsonl.push_str(&kernel_json_row(
                    &cand,
                    &row,
                    self.strict,
                    self.args.prog_flags,
                    self.args.nr_cpu_ids,
                ));
                self.kernel_jsonl.push('\n');

                let mini_accept = mini_accepts(&cand, self.args.nr_cpu_ids);
                if mini_accept {
                    self.mini_accepted += 1;
                } else {
                    self.mini_rejected += 1;
                    self.mini_rejected_kernel_accept += 1;
                }

                let cfg = self.runtime_config(&cand, row.log.is_some());
                let budget_exhausted = self.budget_exhausted();
                if budget_exhausted {
                    self.search_budget_exhausted += 1;
                }
                let search_cfg = if budget_exhausted {
                    self.baseline_search(&cand)
                } else {
                    self.budgeted_search_config(&cand)
                };
                let started = Instant::now();
                let result = search_runtime(&cand.insns, &cfg, &search_cfg);
                self.input_search_secs += started.elapsed().as_secs_f64();
                self.inputs_tried += result.inputs_tried;
                self.note_features(&result.outcome.trace);
                let gap = classify_gap(KernelVerdict::Accept, &result.outcome);
                let kernel_msg = kernel_display_message(&row);
                let mut class_code: Option<String> = None;
                let mut root_cause: Option<String> = None;
                let mut claim_mismatch = false;

                let mut claim_check: Option<ClaimCheckResult> = None;
                if !matches!(result.outcome.status, RuntimeStatus::Violation(_))
                    && let Some(log) = row.log.as_deref()
                    && let Some(check) = claim_check_for(log, &result, &cand.bytes)
                    && check.first_violation().is_some()
                {
                    self.claim_mismatch += 1;
                    claim_mismatch = true;
                    claim_check = Some(check);
                }
                // P2-2 finding status model + strengthened signature
                let status = finding_status(
                    &row_side(&row),
                    &result.outcome,
                    claim_mismatch,
                    self.args.prog_flags.bits() & ProgFlags::TEST_REG_INVARIANTS.bits() != 0,
                    row.message.as_deref(),
                );
                if let Some(status) = status {
                    self.bump_status(status.name());
                }
                let signature =
                    finding_signature_of(&result, claim_check.as_ref(), kernel_msg.as_deref());
                if let Some(signature) = &signature {
                    self.bump_signature(signature);
                }
                if let Some(check) = claim_check.as_ref() {
                    self.write_claim_finding(
                        &cand,
                        &row,
                        &result,
                        gap,
                        kernel_msg.as_deref(),
                        check,
                        status,
                        signature.as_deref(),
                    );
                }

                match gap {
                    GapVerdict::SoundnessGap | GapVerdict::ModelOnlyViolation => {
                        self.kernel_accept_violations += 1;
                        self.violations += 1;
                        if mini_accept {
                            self.mini_accept_violations += 1;
                        }
                        if let Some(v) = result.violation() {
                            class_code = Some(v.class.code().to_string());
                            root_cause = Some(v.root_cause.name().to_string());
                            *self.by_class.entry(v.class.code().to_string()).or_insert(0) += 1;
                            *self
                                .by_cause
                                .entry(v.root_cause.name().to_string())
                                .or_insert(0) += 1;
                            *self
                                .by_prog_type
                                .entry(cand.prog_type.name().to_string())
                                .or_insert(0) += 1;
                        }
                        self.write_runtime_finding(
                            &cand,
                            &row,
                            &result,
                            gap,
                            kernel_msg.as_deref(),
                            mini_accept,
                            status,
                            signature.as_deref(),
                        );
                    }
                    GapVerdict::NoGapFound => {
                        self.kernel_accept_no_gap += 1;
                    }
                    GapVerdict::Unsupported => self.kernel_accept_unsupported += 1,
                    GapVerdict::Inconclusive => self.kernel_accept_inconclusive += 1,
                    GapVerdict::KernelRejectSafe => {}
                }

                let manifest_row = manifest_row_json(
                    &cand,
                    &row,
                    Some(mini_accept),
                    class_code.as_deref(),
                    root_cause.as_deref(),
                    claim_mismatch,
                    self.args.prog_flags,
                    status.map(|s| s.name()),
                    signature.as_deref(),
                );
                self.manifest.push_str(&manifest_row);
                self.manifest.push('\n');
            }
            KernelVerdict::Reject => {
                self.kernel_reject += 1;
                self.kernel_jsonl.push_str(&kernel_json_row(
                    &cand,
                    &row,
                    self.strict,
                    self.args.prog_flags,
                    self.args.nr_cpu_ids,
                ));
                self.kernel_jsonl.push('\n');

                let cfg = self.runtime_config(&cand, false);
                let mut search_cfg = self.budgeted_search_config(&cand);
                search_cfg.max_enum_inputs = 0;
                search_cfg.fuzz_iters = 0;
                let started = Instant::now();
                let result = search_runtime(&cand.insns, &cfg, &search_cfg);
                self.input_search_secs += started.elapsed().as_secs_f64();
                self.inputs_tried += result.inputs_tried;
                self.note_features(&result.outcome.trace);
                let status = finding_status(
                    &row_side(&row),
                    &result.outcome,
                    false,
                    self.args.prog_flags.bits() & ProgFlags::TEST_REG_INVARIANTS.bits() != 0,
                    row.message.as_deref(),
                );
                if let Some(status) = status {
                    self.bump_status(status.name());
                }
                if matches!(result.outcome.status, RuntimeStatus::Clean) {
                    self.kernel_reject_runtime_safe += 1;
                    self.precision_jsonl
                        .push_str(&precision_row_json(&cand, &row));
                    self.precision_jsonl.push('\n');
                } else if matches!(result.outcome.status, RuntimeStatus::Violation(_)) {
                    self.kernel_reject_runtime_violation += 1;
                } else {
                    self.kernel_reject_baseline_skipped += 1;
                }

                let manifest_row = manifest_row_json(
                    &cand,
                    &row,
                    None,
                    None,
                    None,
                    false,
                    self.args.prog_flags,
                    status.map(|s| s.name()),
                    None,
                );
                self.manifest.push_str(&manifest_row);
                self.manifest.push('\n');
            }
            KernelVerdict::Skipped => {
                self.kernel_skipped += 1;
                let manifest_row = manifest_row_json(
                    &cand,
                    &row,
                    None,
                    None,
                    None,
                    false,
                    self.args.prog_flags,
                    None,
                    None,
                );
                self.manifest.push_str(&manifest_row);
                self.manifest.push('\n');
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write_runtime_finding(
        &self,
        cand: &Candidate,
        row: &KernelRow,
        result: &SearchResult,
        verdict: GapVerdict,
        kernel_message: Option<&str>,
        mini_accept: bool,
        status: Option<rand_verifier::fuzz::oracle::FindingStatus>,
        signature: Option<&str>,
    ) {
        let triage = Triage {
            status: status.map(|s| s.name()),
            signature,
            replay: false,
        };
        let fdir = self.findings_dir.join(&cand.id);
        let _ = fs::create_dir_all(&fdir);
        let _ = fs::write(fdir.join("prog.bin"), &cand.bytes);
        write_finding_maps(&fdir, &cand.maps);
        let _ = fs::write(fdir.join("prog.dump"), dump_program(&cand.insns));
        let text = render_text_with_claim(
            &cand.id,
            verdict,
            Confirmation::ModelOnly,
            KernelVerdict::Accept,
            kernel_message,
            result,
            None,
            triage,
        );
        let json = render_json_with_claim(
            &cand.id,
            verdict,
            Confirmation::ModelOnly,
            KernelVerdict::Accept,
            kernel_message,
            result,
            None,
            triage,
        );
        let _ = fs::write(fdir.join("report.txt"), text);
        let _ = fs::write(fdir.join("report.json"), json);
        if let Some(input) = &result.violating_input {
            let _ = fs::write(fdir.join("input.json"), input_to_json(input));
        }
        if let Some(log) = &row.log {
            let _ = fs::write(fdir.join("kernel.log"), log);
        }
        let _ = fs::write(
            fdir.join("meta.json"),
            serde_json::json!({
                "source": cand.source_name.as_str(),
                "prog_type": cand.prog_type.name(),
                "kernel": "accept",
                "kernel_first": true,
                "funnel": "kernel-first",
                "status": status.map(|s| s.name()),
                "signature": signature,
                "confirmation": Confirmation::ModelOnly.name(),
                "mini_accept": mini_accept,
                "class": result.violation().map(|v| v.class.code()),
                "root_cause": result.violation().map(|v| v.root_cause.name()),
                "claim_mismatch": false,
            })
            .to_string(),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn write_claim_finding(
        &self,
        cand: &Candidate,
        row: &KernelRow,
        result: &SearchResult,
        verdict: GapVerdict,
        kernel_message: Option<&str>,
        check: &ClaimCheckResult,
        status: Option<rand_verifier::fuzz::oracle::FindingStatus>,
        signature: Option<&str>,
    ) {
        let triage = Triage {
            status: status.map(|s| s.name()),
            signature,
            replay: false,
        };
        let fdir = self.findings_dir.join(&cand.id);
        let _ = fs::create_dir_all(&fdir);
        let _ = fs::write(fdir.join("prog.bin"), &cand.bytes);
        write_finding_maps(&fdir, &cand.maps);
        let _ = fs::write(fdir.join("prog.dump"), dump_program(&cand.insns));
        let text = render_text_with_claim(
            &cand.id,
            verdict,
            Confirmation::ModelOnly,
            KernelVerdict::Accept,
            kernel_message,
            result,
            Some(check),
            triage,
        );
        let json = render_json_with_claim(
            &cand.id,
            verdict,
            Confirmation::ModelOnly,
            KernelVerdict::Accept,
            kernel_message,
            result,
            Some(check),
            triage,
        );
        let _ = fs::write(fdir.join("report.txt"), text);
        let _ = fs::write(fdir.join("report.json"), json);
        if let Some(log) = &row.log {
            let _ = fs::write(fdir.join("kernel.log"), log);
        }
        let _ = fs::write(
            fdir.join("meta.json"),
            serde_json::json!({
                "source": cand.source_name.as_str(),
                "prog_type": cand.prog_type.name(),
                "kernel": "accept",
                "kernel_first": true,
                "funnel": "kernel-first",
                "status": status.map(|s| s.name()),
                "signature": signature,
                "verdict": "VerifierClaimViolation",
                "claim_mismatch": true,
                "confirmation": Confirmation::ModelOnly.name(),
            })
            .to_string(),
        );
    }

    fn finalize(&mut self, seeds: usize, manifest_all_path: &Path, manifest_all: &str) {
        let mut qemu_retries = 0usize;
        if let Some(q) = self.qemu.as_mut() {
            if let Err(e) = q.flush() {
                eprintln!("gap_mine: qemu flush error: {e}");
            }
            qemu_retries = q.retries();
        }
        self.qemu = None;
        let mut cache_hits = 0usize;
        let mut cache_entries = 0usize;
        if let Some(cache) = &self.verdict_cache {
            cache.save();
            cache_hits = cache.hits;
            cache_entries = cache.entries.len();
        }

        let _ = fs::write(self.manifest_path, &self.manifest);
        let _ = fs::write(self.kernel_jsonl_path, &self.kernel_jsonl);
        let _ = fs::write(self.precision_path, &self.precision_jsonl);
        if self.args.save_all {
            let _ = fs::write(manifest_all_path, manifest_all);
        }

        let kpi = serde_json::json!({
            "kernel_accept_yield": ratio(self.kernel_accept, self.programs_evaluated),
            "runtime_violation_yield": ratio(self.kernel_accept_violations, self.kernel_accept),
            "feature_coverage": {
                "input_channels": self.feature_channels,
                "helper_ids": self.feature_helpers,
                "invariant_classes": self.by_class.keys().collect::<Vec<_>>(),
            },
            "input_search_secs": self.input_search_secs,
            "input_search_ms_per_candidate": ratio(
                (self.input_search_secs * 1000.0) as usize,
                self.programs_evaluated,
            ),
            "confirmation_ratio": ratio(self.kernel_accept_violations, self.violations),
            "false_positive_rate": serde_json::Value::Null,
        });
        let summary = serde_json::json!({
            "seed": self.args.seed,
            "mode": self.args.mode,
            "iters": self.args.iters,
            "seeds": seeds,
            "programs": self.programs_evaluated,
            "decoded": self.decoded,
            "mutate_dropped": self.mutate_dropped,
            "runtime_violations": self.violations,
            "violations": self.violations,
            "violations_mini_accept": self.mini_accept_violations,
            "by_class": self.by_class,
            "by_root_cause": self.by_cause,
            "by_prog_type": self.by_prog_type,
            "elapsed_secs": self.start.elapsed().as_secs_f64(),
            "funnel": "kernel-first",
            "kernel": self.args.kernel,
            "kernel_first": true,
            "kernel_accept": self.kernel_accept,
            "kernel_reject": self.kernel_reject,
            "kernel_skipped": self.kernel_skipped,
            "kernel_accept_violations": self.kernel_accept_violations,
            "kernel_accept_no_gap": self.kernel_accept_no_gap,
            "kernel_accept_unsupported": self.kernel_accept_unsupported,
            "kernel_accept_inconclusive": self.kernel_accept_inconclusive,
            "kernel_reject_runtime_safe": self.kernel_reject_runtime_safe,
            "kernel_reject_runtime_violation": self.kernel_reject_runtime_violation,
            "kernel_reject_baseline_skipped": self.kernel_reject_baseline_skipped,
            "mini_accepted": self.mini_accepted,
            "mini_rejected": self.mini_rejected,
            "mini_rejected_kernel_accept": self.mini_rejected_kernel_accept,
            "claim_mismatch": self.claim_mismatch,
            "deduped": self.deduped,
            "qemu_batches": self.qemu_batches,
            "qemu_batch_retries": qemu_retries,
            "map_candidates": self.map_candidates,
            "by_status": self.by_status,
            "by_signature": self.by_signature,
            "inputs_tried": self.inputs_tried,
            "input_search_secs": self.input_search_secs,
            "verdict_cache_hits": cache_hits,
            "verdict_cache_entries": cache_entries,
            "search_budget_exhausted": self.search_budget_exhausted,
            "nr_cpu_ids": self.args.nr_cpu_ids,
            "kpi": kpi,
        });
        let _ = fs::write(
            self.args.out_dir.join("summary.json"),
            serde_json::to_string_pretty(&summary).unwrap_or_default(),
        );
        println!(
            "gap_mine done: programs={} decoded={} violations={} kernel_accept={} kernel_reject={} kernel_skipped={} seeds={} elapsed={:.1}s -> {}",
            self.programs_evaluated,
            self.decoded,
            self.violations,
            self.kernel_accept,
            self.kernel_reject,
            self.kernel_skipped,
            seeds,
            self.start.elapsed().as_secs_f64(),
            self.args.out_dir.display()
        );
    }
}

fn run(args: Args) {
    if args.kernel == "qemu"
        && let Err(e) = check_qemu_share(args.qemu_dir.as_deref())
    {
        eprintln!("error: {e}");
        process::exit(2);
    }
    let strict = args.strict_rules();
    if args.kernel == "host" && strict {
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

    if args.kernel_first_effective() {
        run_kernel_first(args, seeds);
    } else {
        run_legacy(args, seeds);
    }
}

fn run_legacy(args: Args, seeds: Vec<Seed>) {
    let findings_dir = args.out_dir.join("findings");
    let cand_dir = args.out_dir.join("candidates");
    let cand_progs = cand_dir.join("programs");
    if let Err(e) = fs::create_dir_all(&findings_dir).and_then(|_| fs::create_dir_all(&cand_progs))
    {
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
    let strict = args.strict_rules();
    let mut total = 0usize;
    let mut decoded_ok = 0usize;
    let mut violations = 0usize;
    let mut by_class: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_cause: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_prog_type: BTreeMap<String, usize> = BTreeMap::new();
    let mut mini_accept_violations = 0usize;
    let mut mutate_dropped = 0usize;
    let mut by_status: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_signature: BTreeMap<String, usize> = BTreeMap::new();
    let mut feature_channels: BTreeSet<String> = BTreeSet::new();
    let mut feature_helpers: BTreeSet<i32> = BTreeSet::new();
    let mut input_search_secs = 0.0f64;
    let mut inputs_tried = 0usize;
    let mut search_budget_exhausted = 0usize;
    let mut map_candidates = 0usize;
    let start = Instant::now();

    for i in 0..args.iters {
        total += 1;
        let cand = match make_candidate(&args, &seeds, i, &gen_cfg) {
            CandidateOutcome::Candidate(c) => c,
            CandidateOutcome::MutateDropped => {
                mutate_dropped += 1;
                continue;
            }
            CandidateOutcome::DecodeDropped => continue,
        };
        decoded_ok += 1;
        if !cand.maps.is_empty() {
            map_candidates += 1;
        }
        if args.save_all {
            let _ = fs::write(all_progs.join(format!("{}.bin", cand.id)), &cand.bytes);
            if let Some(maps_raw) = candidate_maps_raw(&cand) {
                let _ = fs::write(all_progs.join(format!("{}.maps", cand.id)), maps_raw);
            }
            manifest_all.push_str(
                &serde_json::json!({
                    "id": cand.id,
                    "name": cand.source_name,
                    "prog_type": cand.prog_type.name(),
                    "expected": null,
                    "source": "gap_mine",
                    "prog_flags": prog_flags_spec(args.prog_flags),
                })
                .to_string(),
            );
            manifest_all.push('\n');
        }

        let cfg = RuntimeConfig {
            prog_type: cand.prog_type,
            maps: cand.maps.clone(),
            max_steps: args.max_steps,
            privileged: !strict,
            stack_limit: args.stack_limit,
            nr_cpu_ids: args.nr_cpu_ids,
            ..RuntimeConfig::default()
        };
        // P2-2 budget scheduling: past the campaign-wide search budget,
        // remaining candidates get a baseline-only search.
        let budget_exhausted =
            args.search_budget_secs > 0.0 && input_search_secs >= args.search_budget_secs;
        if budget_exhausted {
            search_budget_exhausted += 1;
        }
        let remaining_budget = if args.search_budget_secs > 0.0 {
            Some(Duration::from_secs_f64(
                (args.search_budget_secs - input_search_secs).max(0.0),
            ))
        } else {
            None
        };
        let search_cfg = if budget_exhausted {
            SearchConfig {
                max_enum_inputs: 0,
                fuzz_iters: 0,
                concolic: false,
                max_smt_queries: 0,
                seed: mix_seed(args.seed ^ 0x9E37_79B9_7F4A_7C15, i as u64),
                ..SearchConfig::default()
            }
        } else {
            SearchConfig {
                max_enum_inputs: args.max_enum,
                max_candidates: args.max_candidates,
                fuzz_iters: args.fuzz_iters,
                time_budget: remaining_budget,
                seed: mix_seed(args.seed ^ 0x9E37_79B9_7F4A_7C15, i as u64),
                ..SearchConfig::default()
            }
        };
        let started = Instant::now();
        let result: SearchResult = search_runtime(&cand.insns, &cfg, &search_cfg);
        input_search_secs += started.elapsed().as_secs_f64();
        inputs_tried += result.inputs_tried;
        // KPI feature coverage from the executed trace
        if !result.outcome.trace.ctx_reads.is_empty() {
            feature_channels.insert("ctx".to_string());
        }
        if !result.outcome.trace.map_accesses.is_empty() {
            feature_channels.insert("map".to_string());
        }
        if !result.outcome.trace.packet_accesses.is_empty() {
            feature_channels.insert("packet".to_string());
        }
        for (_, id) in &result.outcome.trace.helper_calls {
            feature_channels.insert("helper".to_string());
            feature_helpers.insert(*id);
        }
        // P2-2 finding status model + signature (kernel column skipped).
        let status = finding_status(&SideVerdict::Skipped, &result.outcome, false, false, None);
        if let Some(status) = status {
            *by_status.entry(status.name().to_string()).or_insert(0) += 1;
        }
        let legacy_signature = finding_signature_of(&result, None, None);
        if let Some(signature) = &legacy_signature {
            *by_signature.entry(signature.clone()).or_insert(0) += 1;
        }
        if matches!(result.outcome.status, RuntimeStatus::Violation(_)) {
            violations += 1;
            let v = result.violation().unwrap();
            let mini_accept = mini_accepts(&cand, args.nr_cpu_ids);
            if mini_accept {
                mini_accept_violations += 1;
            }
            *by_class.entry(v.class.code().to_string()).or_insert(0) += 1;
            *by_cause.entry(v.root_cause.name().to_string()).or_insert(0) += 1;
            *by_prog_type
                .entry(cand.prog_type.name().to_string())
                .or_insert(0) += 1;

            let fdir = findings_dir.join(&cand.id);
            let _ = fs::create_dir_all(&fdir);
            let _ = fs::write(fdir.join("prog.bin"), &cand.bytes);
            write_finding_maps(&fdir, &cand.maps);
            let _ = fs::write(fdir.join("prog.dump"), dump_program(&cand.insns));
            let triage = Triage {
                status: status.map(|s| s.name()),
                signature: legacy_signature.as_deref(),
                replay: false,
            };
            let text = render_text_with_claim(
                &cand.id,
                GapVerdict::ModelOnlyViolation,
                Confirmation::ModelOnly,
                KernelVerdict::Skipped,
                Some("pending guest kernel confirmation (gap_mine)"),
                &result,
                None,
                triage,
            );
            let json = render_json_with_claim(
                &cand.id,
                GapVerdict::ModelOnlyViolation,
                Confirmation::ModelOnly,
                KernelVerdict::Skipped,
                Some("pending guest kernel confirmation (gap_mine)"),
                &result,
                None,
                triage,
            );
            let _ = fs::write(fdir.join("report.txt"), &text);
            let _ = fs::write(fdir.join("report.json"), &json);
            if let Some(input) = &result.violating_input {
                let _ = fs::write(fdir.join("input.json"), input_to_json(input));
            }
            let _ = fs::write(
                fdir.join("meta.json"),
                serde_json::json!({
                    "source": cand.source_name,
                    "prog_type": cand.prog_type.name(),
                    "funnel": "legacy",
                    "status": status.map(|s| s.name()),
                    "signature": legacy_signature.as_deref(),
                    "class": v.class.code(),
                    "root_cause": v.root_cause.name(),
                    "mini_accept": mini_accept,
                })
                .to_string(),
            );

            let _ = fs::write(cand_progs.join(format!("{}.bin", cand.id)), &cand.bytes);
            if let Some(maps_raw) = candidate_maps_raw(&cand) {
                let _ = fs::write(cand_progs.join(format!("{}.maps", cand.id)), maps_raw);
            }
            manifest.push_str(
                &serde_json::json!({
                    "id": cand.id,
                    "name": cand.source_name,
                    "prog_type": cand.prog_type.name(),
                    "expected": null,
                    "source": "gap_mine",
                    "class": v.class.code(),
                    "root_cause": v.root_cause.name(),
                    "status": status.map(|s| s.name()),
                    "signature": legacy_signature.as_deref(),
                    "mini_accept": mini_accept,
                    "prog_flags": prog_flags_spec(args.prog_flags),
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
    let legacy_kpi = serde_json::json!({
        "kernel_accept_yield": 0.0,
        "runtime_violation_yield": serde_json::Value::Null,
        "feature_coverage": {
            "input_channels": feature_channels,
            "helper_ids": feature_helpers,
            "invariant_classes": by_class.keys().collect::<Vec<_>>(),
        },
        "input_search_secs": input_search_secs,
        "input_search_ms_per_candidate": if total == 0 {
            serde_json::Value::Null
        } else {
            serde_json::json!(input_search_secs * 1000.0 / total as f64)
        },
        "confirmation_ratio": 0.0,
        "false_positive_rate": serde_json::Value::Null,
    });
    let summary = serde_json::json!({
        "seed": args.seed,
        "mode": args.mode,
        "iters": args.iters,
        "seeds": seeds.len(),
        "programs": total,
        "decoded": decoded_ok,
        "mutate_dropped": mutate_dropped,
        "runtime_violations": violations,
        "violations": violations,
        "violations_mini_accept": mini_accept_violations,
        "by_class": by_class,
        "by_root_cause": by_cause,
        "by_prog_type": by_prog_type,
        "elapsed_secs": start.elapsed().as_secs_f64(),
        "funnel": "legacy",
        "kernel": args.kernel,
        "kernel_first": false,
        "kernel_accept": 0,
        "kernel_reject": 0,
        "kernel_skipped": 0,
        "kernel_accept_violations": 0,
        "kernel_accept_no_gap": 0,
        "kernel_accept_unsupported": 0,
        "kernel_accept_inconclusive": 0,
        "kernel_reject_runtime_safe": 0,
        "kernel_reject_runtime_violation": 0,
        "kernel_reject_baseline_skipped": 0,
        "mini_accepted": 0,
        "mini_rejected": 0,
        "mini_rejected_kernel_accept": 0,
        "claim_mismatch": 0,
        "deduped": 0,
        "by_status": by_status,
        "by_signature": by_signature,
        "inputs_tried": inputs_tried,
        "input_search_secs": input_search_secs,
        "verdict_cache_hits": 0,
        "verdict_cache_entries": 0,
        "search_budget_exhausted": search_budget_exhausted,
        "kpi": legacy_kpi,
        "qemu_batches": 0,
        "qemu_batch_retries": 0,
        "map_candidates": map_candidates,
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

fn run_kernel_first(args: Args, seeds: Vec<Seed>) {
    let findings_dir = args.out_dir.join("findings");
    let cand_dir = args.out_dir.join("candidates");
    let cand_progs = cand_dir.join("programs");
    if let Err(e) = fs::create_dir_all(&findings_dir).and_then(|_| fs::create_dir_all(&cand_progs))
    {
        eprintln!("error: cannot create output dirs: {e}");
        process::exit(2);
    }
    let manifest_path = cand_dir.join("manifest.jsonl");
    let kernel_jsonl_path = args.out_dir.join("kernel.jsonl");
    let precision_path = args.out_dir.join("precision-candidates.jsonl");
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
    let strict = args.strict_rules();
    let mut state = FunnelState::new(
        &args,
        strict,
        &findings_dir,
        &cand_progs,
        &manifest_path,
        &kernel_jsonl_path,
        &precision_path,
    );
    let mut pending: Vec<Candidate> = Vec::with_capacity(QEMU_BATCH);

    for i in 0..args.iters {
        let cand = match make_candidate(&args, &seeds, i, &gen_cfg) {
            CandidateOutcome::Candidate(c) => c,
            CandidateOutcome::MutateDropped => {
                state.mutate_dropped += 1;
                continue;
            }
            CandidateOutcome::DecodeDropped => continue,
        };
        state.decoded += 1;
        if args.save_all {
            let _ = fs::write(all_progs.join(format!("{}.bin", cand.id)), &cand.bytes);
            if let Some(maps_raw) = candidate_maps_raw(&cand) {
                let _ = fs::write(all_progs.join(format!("{}.maps", cand.id)), maps_raw);
            }
            manifest_all.push_str(
                &serde_json::json!({
                    "id": cand.id,
                    "name": cand.source_name,
                    "prog_type": cand.prog_type.name(),
                    "expected": null,
                    "source": "gap_mine",
                    "prog_flags": prog_flags_spec(args.prog_flags),
                })
                .to_string(),
            );
            manifest_all.push('\n');
        }
        if state.seen.contains_key(&cand.bytes) {
            state.deduped += 1;
            continue;
        }
        state.seen.insert(cand.bytes.clone(), cand.iter);
        pending.push(cand);
        if pending.len() >= QEMU_BATCH {
            state.process_batch(std::mem::take(&mut pending));
        }

        if args.progress > 0 && (i + 1) % args.progress == 0 {
            eprintln!(
                "gap_mine: {}/{} decoded={} evaluations={} violations={} dropped={} elapsed={:.1}s",
                i + 1,
                args.iters,
                state.decoded,
                state.programs_evaluated,
                state.violations,
                state.mutate_dropped,
                state.start.elapsed().as_secs_f64()
            );
        }
    }
    if !pending.is_empty() {
        state.process_batch(pending);
    }
    state.finalize(seeds.len(), &all_dir.join("manifest.jsonl"), &manifest_all);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn args(argv: &[&str]) -> Result<Args, String> {
        let owned: Vec<String> = argv.iter().map(|s| s.to_string()).collect();
        parse_args_from(&owned)
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rv-gap-mine-{name}-{}", process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn kernel_first_without_kernel_is_usage_error() {
        assert!(args(&["--kernel-first", "--iters", "1"]).is_err());
    }

    #[test]
    fn qemu_kernel_implies_kernel_first() {
        let a = args(&[
            "--kernel",
            "qemu",
            "--qemu-dir",
            "/tmp/share",
            "--iters",
            "1",
        ])
        .unwrap();
        assert!(a.kernel_first_effective());
        let a = args(&["--kernel", "host", "--iters", "1"]).unwrap();
        assert!(a.kernel_first_effective());
        let a = args(&["--iters", "1"]).unwrap();
        assert!(!a.kernel_first_effective());
    }

    #[test]
    fn flags_parse_and_reject_unknown() {
        let a = args(&["--flags", "reg-invariants", "--iters", "1"]).unwrap();
        assert_eq!(a.prog_flags.bits(), 1 << 7);
        assert!(args(&["--flags", "bogus", "--iters", "1"]).is_err());
    }

    #[test]
    fn qemu_share_precheck_requires_dirs_and_marker() {
        assert!(check_qemu_share(None).is_err());
        let dir = scratch("share");
        assert!(check_qemu_share(Some(&dir)).is_err());
        fs::create_dir_all(dir.join("job")).unwrap();
        fs::create_dir_all(dir.join("out")).unwrap();
        assert!(check_qemu_share(Some(&dir)).is_err());
        fs::write(dir.join("guest-ready"), b"1").unwrap();
        assert!(check_qemu_share(Some(&dir)).is_ok());
        let _ = fs::remove_dir_all(&dir);
    }

    fn safe_candidate(id: &str, iter: usize) -> Candidate {
        let insns = [BpfInsn::MovImm { dst: 0, imm: 0 }, BpfInsn::Exit];
        let bytes: Vec<u8> = insns.iter().flat_map(insn_lib::encode).collect();
        Candidate {
            id: id.to_string(),
            source_name: format!("gen-{iter}"),
            iter,
            insns: decode_program(&bytes).unwrap(),
            bytes,
            prog_type: ProgType::SocketFilter,
            maps: HashMap::new(),
            maps_raw: None,
        }
    }

    struct Scratch {
        dir: PathBuf,
        findings: PathBuf,
        cand_progs: PathBuf,
        manifest: PathBuf,
        kernel_jsonl: PathBuf,
        precision: PathBuf,
    }

    impl Scratch {
        fn new(name: &str) -> Self {
            let dir = scratch(name);
            let findings = dir.join("findings");
            let cand_progs = dir.join("cand");
            fs::create_dir_all(&findings).unwrap();
            fs::create_dir_all(&cand_progs).unwrap();
            Self {
                findings,
                cand_progs,
                manifest: dir.join("manifest.jsonl"),
                kernel_jsonl: dir.join("kernel.jsonl"),
                precision: dir.join("precision.jsonl"),
                dir,
            }
        }
    }

    fn seeded_state<'a>(
        a: &'a Args,
        scratch: &'a Scratch,
        candidates: &[Candidate],
    ) -> FunnelState<'a> {
        let strict = a.strict_rules();
        let mut state = FunnelState::new(
            a,
            strict,
            &scratch.findings,
            &scratch.cand_progs,
            &scratch.manifest,
            &scratch.kernel_jsonl,
            &scratch.precision,
        );
        let tag = resolve_kernel_tag(a).expect("host kernel tag");
        let cache = state.verdict_cache.as_mut().expect("cache open");
        for cand in candidates {
            let key = verdict_cache_key(
                &tag,
                strict,
                a.prog_flags.bits(),
                cand.prog_type.name(),
                a.nr_cpu_ids,
                &cand.maps,
                &cand.bytes,
            );
            cache.entries.insert(
                key,
                VerdictCacheRow {
                    kernel_tag: tag.clone(),
                    strict,
                    prog_flags: a.prog_flags.bits(),
                    prog_type: cand.prog_type.name().to_string(),
                    nr_cpu_ids: a.nr_cpu_ids,
                    verdict: KernelVerdict::Accept,
                    message: None,
                    insn_idx: None,
                },
            );
        }
        state
    }

    #[test]
    fn p2_2_flags_parse() {
        let a = args(&[
            "--kernel",
            "host",
            "--verdict-cache",
            "/tmp/vc.jsonl",
            "--kernel-tag",
            "bpf-next-7.4.0-rc7",
            "--search-budget-secs",
            "3",
            "--iters",
            "1",
        ])
        .unwrap();
        assert_eq!(a.verdict_cache, Some(PathBuf::from("/tmp/vc.jsonl")));
        assert_eq!(a.kernel_tag.as_deref(), Some("bpf-next-7.4.0-rc7"));
        assert!((a.search_budget_secs - 3.0).abs() < f64::EPSILON);
        // kernel == none would make the cache meaningless
        assert!(args(&["--verdict-cache", "/tmp/vc.jsonl", "--iters", "1"]).is_err());
        assert!(args(&["--search-budget-secs", "-2", "--iters", "1"]).is_err());
    }

    /// P2-2 verdict hash cache: a seeded ACCEPT row serves the kernel
    /// column without a bpf() syscall and the cache file is persisted.
    #[test]
    fn verdict_cache_serves_rows_and_persists() {
        let scratch = Scratch::new("vcache");
        let cache_path = scratch.dir.join("cache.jsonl");
        let a = args(&[
            "--kernel",
            "host",
            "--verdict-cache",
            cache_path.to_str().unwrap(),
            "--iters",
            "1",
            "--out-dir",
            scratch.dir.to_str().unwrap(),
            "--progress",
            "0",
        ])
        .unwrap();
        let cand = safe_candidate("gen-1-0", 0);
        let mut state = seeded_state(&a, &scratch, std::slice::from_ref(&cand));
        state.process_batch(vec![cand]);
        assert_eq!(state.programs_evaluated, 1);
        assert_eq!(state.kernel_accept, 1, "cached ACCEPT row used");
        state.finalize(0, &scratch.dir.join("all-manifest.jsonl"), "");
        let text = fs::read_to_string(&cache_path).unwrap();
        assert!(text.contains("\"verdict\":\"ACCEPT\""), "{text}");
        let summary: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(scratch.dir.join("summary.json")).unwrap())
                .unwrap();
        assert_eq!(summary["verdict_cache_hits"], 1);
        assert_eq!(summary["verdict_cache_entries"], 1);
        assert!(summary["by_status"].is_object());
        assert!(summary["by_signature"].is_object());
        for key in [
            "kernel_accept_yield",
            "runtime_violation_yield",
            "feature_coverage",
            "input_search_secs",
            "confirmation_ratio",
            "false_positive_rate",
        ] {
            assert!(summary["kpi"].get(key).is_some(), "missing kpi.{key}");
        }
    }

    /// P2-2 runtime search budget scheduling downgrades later candidates
    /// to a baseline-only search.
    #[test]
    fn search_budget_downgrades_remaining_candidates() {
        let scratch = Scratch::new("budget");
        let cache_path = scratch.dir.join("cache.jsonl");
        let a = args(&[
            "--kernel",
            "host",
            "--verdict-cache",
            cache_path.to_str().unwrap(),
            "--search-budget-secs",
            "0.000000001",
            "--max-enum",
            "16",
            "--fuzz-iters",
            "16",
            "--iters",
            "2",
            "--out-dir",
            scratch.dir.to_str().unwrap(),
            "--progress",
            "0",
        ])
        .unwrap();
        let first = safe_candidate("gen-1-0", 0);
        let second = safe_candidate("gen-1-1", 1);
        let mut state = seeded_state(&a, &scratch, &[first.clone(), second.clone()]);
        state.process_batch(vec![first]);
        let after_first = state.inputs_tried;
        assert!(after_first > 0);
        assert_eq!(state.search_budget_exhausted, 0);
        state.process_batch(vec![second]);
        assert_eq!(state.search_budget_exhausted, 1);
        // the downgraded candidate adds only the baseline execution
        assert_eq!(state.inputs_tried - after_first, 1);
    }

    /// #204: generation-mode candidates carry the generator's GenMeta
    /// maps into the candidate sidecar and the runtime config.
    #[test]
    fn gen_mode_carries_gen_meta_maps_into_runtime_config() {
        let scratch = Scratch::new("gen-maps");
        let a = args(&[
            "--mode",
            "gen",
            "--idiom-ratio",
            "100",
            "--iters",
            "1",
            "--out-dir",
            scratch.dir.to_str().unwrap(),
            "--progress",
            "0",
        ])
        .unwrap();
        let gen_cfg = GenConfig {
            min_len: a.min_len,
            max_len: a.max_len,
        };
        let mut found = None;
        for iter in 0..200 {
            if let CandidateOutcome::Candidate(cand) = make_candidate(&a, &[], iter, &gen_cfg)
                && !cand.maps.is_empty()
            {
                found = Some(cand);
                break;
            }
        }
        let cand = found.expect("generator never chose a map idiom in 200 iterations");
        let raw = candidate_maps_raw(&cand).expect("candidate maps sidecar");
        assert_eq!(
            rand_verifier::env::parse_maps_json(&raw).unwrap(),
            cand.maps
        );
        let state = FunnelState::new(
            &a,
            a.strict_rules(),
            &scratch.findings,
            &scratch.cand_progs,
            &scratch.manifest,
            &scratch.kernel_jsonl,
            &scratch.precision,
        );
        let cfg = state.runtime_config(&cand, false);
        assert_eq!(cfg.maps, cand.maps);
    }

    /// #204: the verdict cache key includes the map registry, so the
    /// same program bytes with a different maps sidecar never reuse a
    /// cached kernel verdict; non-map keys are unchanged.
    #[test]
    fn verdict_cache_key_includes_map_metadata() {
        let empty = HashMap::new();
        let array = HashMap::from([(1, MapInfo::array_default())]);
        let ringbuf = HashMap::from([(
            1,
            MapInfo {
                map_type: MapType::Ringbuf,
                key_size: 0,
                value_size: 0,
                max_entries: 4096,
            },
        )]);
        let base = verdict_cache_key("tag", false, 0, "socket_filter", 1, &empty, b"prog");
        let array_key = verdict_cache_key("tag", false, 0, "socket_filter", 1, &array, b"prog");
        let ringbuf_key = verdict_cache_key("tag", false, 0, "socket_filter", 1, &ringbuf, b"prog");
        assert_ne!(base, array_key);
        assert_ne!(array_key, ringbuf_key);
        // the CPU count is part of the key (#203): helper 8 verdicts
        // depend on the guest's nr_cpu_ids
        let two_cpus = verdict_cache_key("tag", false, 0, "socket_filter", 2, &empty, b"prog");
        assert_ne!(base, two_cpus);
    }

    /// #204: finding artifacts written by the miner carry maps.json and
    /// gap_find's sidecar lookup reloads it from prog.bin.
    #[test]
    fn finding_artifact_carries_maps_json() {
        let scratch = Scratch::new("finding-maps");
        let a = args(&[
            "--iters",
            "1",
            "--out-dir",
            scratch.dir.to_str().unwrap(),
            "--progress",
            "0",
        ])
        .unwrap();
        let mut cand = safe_candidate("gen-1-0", 0);
        cand.maps = HashMap::from([(1, MapInfo::array_default())]);
        cand.maps_raw = Some(maps_to_sidecar_json(&cand.maps));
        let state = FunnelState::new(
            &a,
            a.strict_rules(),
            &scratch.findings,
            &scratch.cand_progs,
            &scratch.manifest,
            &scratch.kernel_jsonl,
            &scratch.precision,
        );
        let cfg = state.runtime_config(&cand, false);
        let search_cfg = SearchConfig {
            max_enum_inputs: 0,
            fuzz_iters: 0,
            concolic: false,
            max_smt_queries: 0,
            ..SearchConfig::default()
        };
        let result = search_runtime(&cand.insns, &cfg, &search_cfg);
        let row = KernelRow {
            verdict: KernelVerdict::Accept,
            message: None,
            insn_idx: None,
            errno: None,
            log: None,
        };
        state.write_runtime_finding(
            &cand,
            &row,
            &result,
            GapVerdict::ModelOnlyViolation,
            None,
            true,
            None,
            None,
        );
        let fdir = scratch.findings.join("gen-1-0");
        let text = fs::read_to_string(fdir.join("maps.json")).unwrap();
        assert_eq!(
            rand_verifier::env::parse_maps_json(&text).unwrap(),
            cand.maps
        );
        let reloaded =
            rand_verifier::env::parse_maps_sidecar(fdir.join("prog.bin").to_str().unwrap());
        assert_eq!(reloaded, cand.maps);
    }

    #[test]
    fn qemu_job_names_are_sanitized_and_unique() {
        let mut used = HashSet::new();
        assert_eq!(qemu_job_name("a b/c", 0, &mut used), "a_b_c");
        assert_eq!(qemu_job_name("a b/c", 1, &mut used), "a_b_c-1");
        assert_eq!(qemu_job_name("", 2, &mut used), "job2");
    }
}
