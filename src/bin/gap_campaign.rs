//! gap_campaign: generated-program campaign for the runtime GAP axis.
//!
//! Legacy mode (`--kernel none|host` without `--kernel-first`) keeps the
//! mini prefilter (only programs accepted by rand-verifier's abstract axis
//! are runtime-checked), then runs input search on the sanitizing runtime.
//! Kernel-first mode (`--kernel-first`, or `--kernel qemu`) evaluates every
//! candidate with the kernel column first (batched over the 9p share for
//! qemu), and only kernel-ACCEPT programs get mini stats, full runtime
//! search and claim checking. Kernel-REJECT programs get a baseline-only
//! runtime check and are recorded in `precision-candidates.jsonl`.
//!
//! Violations are written as finding artifacts (`prog.bin`, `prog.dump`,
//! `report.json`, `report.txt`, `input.json`, ...) and summarized in
//! `<out-dir>/summary.json` alongside `kernel.jsonl` and
//! `precision-candidates.jsonl`.
//!
//! Exit codes: 0 = campaign completed, findings or not; 2 = error; 3 = usage.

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
use rand_verifier::fuzz::insn_lib::encode;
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
    seed: u64,
    iters: usize,
    idiom_ratio: u64,
    min_len: usize,
    max_len: usize,
    kernel: String,
    qemu_dir: Option<PathBuf>,
    kernel_first: bool,
    prog_flags: ProgFlags,
    strict: bool,
    search: SearchConfig,
    /// P2-2: persistent verdict hash cache file (kernel-first funnel
    /// only). Keys hash the full verdict context — kernel tag, strict
    /// mode, prog_flags, prog type and the program bytes — so cached
    /// verdicts are never reused across kernels or configurations.
    verdict_cache: Option<PathBuf>,
    /// Explicit kernel identity tag for the verdict cache (`--kernel qemu`
    /// has no host uname to key on; without a tag the cache is disabled).
    kernel_tag: Option<String>,
    /// P2-2: campaign-wide runtime input-search wall-clock budget in
    /// seconds (0 = unlimited, the default). Once exceeded, remaining
    /// candidates are deterministically downgraded to baseline-only
    /// search and counted in `search_budget_exhausted`.
    search_budget_secs: f64,
    out_dir: PathBuf,
    json: bool,
    quiet: bool,
    /// Modeled kernel `nr_cpu_ids` (#203): bounds the helper 8
    /// (`bpf_get_smp_processor_id`) return to `[0, nr_cpu_ids - 1]`.
    nr_cpu_ids: u32,
}

impl Args {
    fn kernel_first_effective(&self) -> bool {
        self.kernel_first || self.kernel == "qemu"
    }
}

fn usage() -> &'static str {
    "usage: gap_campaign [options]\n\
     \n\
     options:\n\
       --seed <n>             campaign seed (default 1)\n\
       --iters <n>            generated programs (default 1000)\n\
       --idiom-ratio <pct>    idiom template probability (default 50)\n\
       --min-len <n>          generated body min length (default 1)\n\
       --max-len <n>          generated body max length (default 40)\n\
       --kernel none|host|qemu kernel verifier column (default none)\n\
       --qemu-dir <share>     9p share for --kernel qemu (job/, out/, guest-ready)\n\
       --kernel-first         kernel column before runtime search (removes mini gate)\n\
       --flags <spec>         verifier prog_flags (none|rnd-hi32|state-freq|reg-invariants)\n\
       --strict               unprivileged runtime/kernel rules\n\
       --max-enum <n>         boundary enumeration budget (default 256)\n\
       --max-candidates <n>   candidate-list cap per program (default 4096)\n\
       --fuzz-iters <n>       mutation iterations (default 500)\n\
       --concolic             enable concolic/SMT input synthesis (default)\n\
       --no-concolic          disable concolic and branch-constraint search\n\
       --no-smt               use algebraic branch guidance without z3\n\
       --max-smt-queries <n>  concolic branch-query budget (default 128)\n\
       --verdict-cache <file> persistent kernel-verdict hash cache (JSONL;\n\
                              kernel-first only; cached rows skip the kernel\n\
                              column and claim-oracle log retrieval)\n\
       --kernel-tag <tag>     kernel identity tag for the verdict cache\n\
                              (host default: uname -r; qemu: required or\n\
                              RV_QEMU_KERNEL_TAG, else the cache is disabled)\n\
       --search-budget-secs <n> campaign-wide input-search budget; when\n\
                              exceeded, remaining candidates get baseline-\n\
                              only search (0 = unlimited, default)\n\
       --nr-cpu-ids <n>       modeled kernel nr_cpu_ids for the helper 8\n\
                              (bpf_get_smp_processor_id) return range\n\
                              (default: RV_NR_CPU_IDS, else the qemu guest's\n\
                              recorded CPU count, else 1)\n\
       --out-dir <dir>        artifact directory (default fuzz-out/gap-campaign-<seed>)\n\
       --json                 print the summary JSON\n\
       --quiet                suppress progress output\n\
       -h, --help             show this help\n"
}

fn parse_args() -> Result<Args, String> {
    let argv: Vec<String> = env::args().skip(1).collect();
    parse_args_from(&argv)
}

fn parse_args_from(argv: &[String]) -> Result<Args, String> {
    let mut seed = 1u64;
    let mut iters = 1000usize;
    let mut idiom_ratio = 50u64;
    let mut min_len = 1usize;
    let mut max_len = 40usize;
    let mut kernel = "none".to_string();
    let mut qemu_dir: Option<PathBuf> = None;
    let mut kernel_first = false;
    let mut prog_flags = ProgFlags::default();
    let mut strict = false;
    let mut search = SearchConfig {
        max_enum_inputs: 256,
        fuzz_iters: 500,
        ..SearchConfig::default()
    };
    let mut out_dir: Option<PathBuf> = None;
    let mut json = false;
    let mut quiet = false;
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
            "--strict" => strict = true,
            "--max-enum" => {
                search.max_enum_inputs = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --max-enum".to_string())?
            }
            "--max-candidates" => {
                search.max_candidates = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --max-candidates".to_string())?
            }
            "--fuzz-iters" => {
                search.fuzz_iters = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --fuzz-iters".to_string())?
            }
            "--concolic" => search.concolic = true,
            "--no-concolic" => search.concolic = false,
            "--no-smt" => search.use_smt = false,
            "--max-smt-queries" => {
                search.max_smt_queries = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --max-smt-queries".to_string())?
            }
            "--nr-cpu-ids" => {
                let v = next(&mut i, arg)?;
                nr_cpu_ids = Some(
                    parse_nr_cpu_ids(&v)
                        .ok_or_else(|| format!("invalid --nr-cpu-ids {v} (expected >= 1)"))?,
                );
            }
            "--out-dir" => out_dir = Some(PathBuf::from(next(&mut i, arg)?)),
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
            "--json" => json = true,
            "--quiet" => quiet = true,
            a if a.starts_with('-') => return Err(format!("unknown flag {a}")),
            a => return Err(format!("unexpected argument {a}")),
        }
        i += 1;
    }
    if kernel_first && kernel == "none" {
        return Err("--kernel-first requires --kernel host|qemu".to_string());
    }
    let kernel_first_effective = kernel_first || kernel == "qemu";
    if verdict_cache.is_some() && !kernel_first_effective {
        return Err("--verdict-cache requires --kernel-first (the legacy funnel keeps its baseline behaviour)".to_string());
    }
    // CPU count precedence (#203): explicit --nr-cpu-ids, then
    // RV_NR_CPU_IDS, then the qemu guest's recorded CPU count, else 1.
    let nr_cpu_ids = nr_cpu_ids
        .or_else(|| {
            std::env::var("RV_NR_CPU_IDS")
                .ok()
                .and_then(|v| parse_nr_cpu_ids(&v))
        })
        .or_else(|| qemu_dir.as_deref().and_then(read_guest_nr_cpus))
        .unwrap_or(rand_verifier::env::DEFAULT_NR_CPU_IDS);
    Ok(Args {
        seed,
        iters,
        idiom_ratio,
        min_len,
        max_len,
        kernel,
        qemu_dir,
        kernel_first,
        prog_flags,
        strict,
        search,
        verdict_cache,
        kernel_tag,
        search_budget_secs,
        out_dir: out_dir.unwrap_or_else(|| PathBuf::from(format!("fuzz-out/gap-campaign-{seed}"))),
        json,
        quiet,
        nr_cpu_ids,
    })
}

/// Write the finding directory's `maps.json` sidecar when the candidate
/// uses maps (#204), matching the generator's GenMeta and the kernel
/// column's map registry.
fn write_finding_maps(dir: &Path, maps: &HashMap<u32, MapInfo>) {
    if !maps.is_empty() {
        let _ = fs::write(dir.join("maps.json"), maps_to_sidecar_json(maps));
    }
}

fn dump_program(insns: &[BpfInsn]) -> String {
    let mut out = String::new();
    for (pc, insn) in insns.iter().enumerate() {
        out.push_str(&format!("{:4}: {}\n", pc, disassemble(insn)));
    }
    out
}

/// A ratio that is `None` (JSON null) when the denominator is zero.
fn ratio(part: usize, total: usize) -> Option<f64> {
    if total == 0 {
        None
    } else {
        Some(part as f64 / total as f64)
    }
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
    /// P2-2 finding status model: finding counts per
    /// `oracle::FindingStatus::name()` (cross-checked by
    /// tools/validate_gap_funnel.py against the classic counters).
    by_status: BTreeMap<String, usize>,
    /// P2-2 finding signatures (class, pc/insn pattern, claimed-vs-actual,
    /// verifier reason) with the per-signature variant count — the triage
    /// dedup view over the stored per-candidate findings.
    by_signature: BTreeMap<String, usize>,
    /// Runtime input channels observed across executed traces (KPI
    /// feature coverage).
    feature_channels: BTreeSet<String>,
    /// Distinct helper ids observed across executed traces.
    feature_helpers: BTreeSet<i32>,
    /// Total wall-clock seconds spent in the runtime input search.
    input_search_secs: f64,
    verdict_cache_hits: usize,
    verdict_cache_entries: usize,
    search_budget_exhausted: usize,
    findings: Vec<String>,
    funnel: String,
    kernel: String,
    kernel_first: bool,
    kernel_accept_violations: usize,
    kernel_accept_no_gap: usize,
    kernel_accept_unsupported: usize,
    kernel_accept_inconclusive: usize,
    kernel_reject_runtime_safe: usize,
    kernel_reject_runtime_violation: usize,
    kernel_reject_baseline_skipped: usize,
    mini_rejected_kernel_accept: usize,
    claim_mismatch: usize,
    deduped: usize,
    qemu_batches: usize,
    qemu_batch_retries: usize,
    /// Candidates carrying generator map metadata (GenMeta, #204).
    map_candidates: usize,
}

impl Summary {
    fn new(kernel: &str, kernel_first: bool) -> Self {
        Self {
            funnel: if kernel_first {
                "kernel-first".to_string()
            } else {
                "legacy".to_string()
            },
            kernel: kernel.to_string(),
            kernel_first,
            ..Summary::default()
        }
    }

    /// The P2-2 KPI block: kernel-accept yield, feature coverage, input
    /// search time and the confirmation ratio. The false-positive rate of
    /// the runtime model is measured against the known-good ACCEPT corpus
    /// by `tools/validate-runtime-corpus.py --json` (it needs kernel
    /// ground truth a campaign cannot produce in-process), so it is
    /// reported as null here.
    fn kpi_json(&self) -> serde_json::Value {
        serde_json::json!({
            "kernel_accept_yield": ratio(self.kernel_accept, self.programs),
            "runtime_violation_yield": ratio(self.kernel_accept_violations, self.kernel_accept),
            "feature_coverage": {
                "input_channels": self.feature_channels.iter().collect::<Vec<_>>(),
                "helper_ids": self.feature_helpers.iter().copied().collect::<Vec<_>>(),
                "invariant_classes": self.by_class.keys().collect::<Vec<_>>(),
            },
            "input_search_secs": self.input_search_secs,
            "input_search_ms_per_candidate": ratio(
                (self.input_search_secs * 1000.0) as usize,
                self.programs,
            ),
            "confirmation_ratio": ratio(self.kernel_accept_violations, self.violations),
            "false_positive_rate": serde_json::Value::Null,
        })
    }

    /// Record the runtime input channels / helper ids one execution trace
    /// observed (KPI feature coverage).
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

    fn to_json(&self, seed: u64, iters: usize, nr_cpu_ids: u32) -> String {
        serde_json::json!({
            "seed": seed,
            "iters": iters,
            "nr_cpu_ids": nr_cpu_ids,
            "programs": self.programs,
            "mini_rejected": self.mini_rejected,
            "mini_accepted": self.mini_accepted,
            "kernel_accept": self.kernel_accept,
            "kernel_reject": self.kernel_reject,
            "kernel_skipped": self.kernel_skipped,
            "no_gap_found": self.no_gap_found,
            "violations": self.violations,
            "unsupported": self.unsupported,
            "inconclusive": self.inconclusive,
            "inputs_tried": self.inputs_tried,
            "by_class": &self.by_class,
            "by_root_cause": &self.by_root_cause,
            "by_status": &self.by_status,
            "by_signature": &self.by_signature,
            "kpi": self.kpi_json(),
            "input_search_secs": self.input_search_secs,
            "verdict_cache_hits": self.verdict_cache_hits,
            "verdict_cache_entries": self.verdict_cache_entries,
            "search_budget_exhausted": self.search_budget_exhausted,
            "findings": &self.findings,
            "funnel": self.funnel.as_str(),
            "kernel": self.kernel.as_str(),
            "kernel_first": self.kernel_first,
            "kernel_accept_violations": self.kernel_accept_violations,
            "kernel_accept_no_gap": self.kernel_accept_no_gap,
            "kernel_accept_unsupported": self.kernel_accept_unsupported,
            "kernel_accept_inconclusive": self.kernel_accept_inconclusive,
            "kernel_reject_runtime_safe": self.kernel_reject_runtime_safe,
            "kernel_reject_runtime_violation": self.kernel_reject_runtime_violation,
            "kernel_reject_baseline_skipped": self.kernel_reject_baseline_skipped,
            "mini_rejected_kernel_accept": self.mini_rejected_kernel_accept,
            "claim_mismatch": self.claim_mismatch,
            "deduped": self.deduped,
            "qemu_batches": self.qemu_batches,
            "qemu_batch_retries": self.qemu_batch_retries,
            "map_candidates": self.map_candidates,
        })
        .to_string()
    }
}

#[derive(Clone)]
struct Candidate {
    id: String,
    source_name: String,
    iter: usize,
    bytes: Vec<u8>,
    insns: Vec<BpfInsn>,
    prog_type: ProgType,
    /// Map registry (`fd -> MapInfo`) from the generator's GenMeta (#204).
    maps: HashMap<u32, MapInfo>,
    /// Deterministic maps sidecar JSON for the candidate, if it uses maps.
    maps_raw: Option<String>,
}

fn make_campaign_candidate(args: &Args, iter: usize, gen_cfg: &GenConfig) -> Option<Candidate> {
    let mix = mix_seed(args.seed, iter as u64);
    let mut generator = Generator::new(mix);
    let (insns, meta) = generator.gen_mixed_program_with_meta(gen_cfg, args.idiom_ratio);
    let bytes: Vec<u8> = insns.iter().flat_map(encode).collect();
    let decoded = decode_program(&bytes).ok()?;
    Some(Candidate {
        id: format!("gen-{}-{}", args.seed, iter),
        source_name: format!("gen-{}", iter),
        iter,
        bytes,
        insns: decoded,
        prog_type: ProgType::SocketFilter,
        maps: meta.map_registry(),
        maps_raw: meta.maps_sidecar_json(),
    })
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

fn claim_check_for(
    log: &str,
    result: &SearchResult,
    insns: &[BpfInsn],
) -> Option<ClaimCheckResult> {
    if log.trim().is_empty() {
        return None;
    }
    let claims = parse_verifier_claims(log);
    if claims.truncated_or_incomplete {
        return None;
    }
    Some(check_claims_for_program(
        &claims,
        &result.outcome.trace,
        Some(insns),
    ))
}

// ── P2-2: persistent kernel-verdict hash cache ────────────────────────────
//
// Re-runs and re-mining campaigns re-ask the kernel column for thousands of
// identical (program, prog_type, prog_flags, caps) tuples. The cache keys
// the FULL verdict context with FNV-1a — kernel tag, strict mode, prog
// flags, prog type and the program bytes — so a verdict is never reused
// across kernels or loader configurations. Only trustworthy kernel
// ACCEPT/REJECT rows are cached (never an infrastructure skip: privilege,
// timeout, invalid program are not verdicts). Cached rows carry no verifier
// log, so claim-oracle checking needs a fresh ask (documented in usage).

/// One cached kernel verdict with its full key context (defends against
/// hash collisions: a hit must also match the stored context).
#[derive(Clone)]
struct VerdictCacheRow {
    kernel_tag: String,
    strict: bool,
    prog_flags: u32,
    prog_type: String,
    /// The modeled kernel `nr_cpu_ids` (#203): helper 8
    /// (`bpf_get_smp_processor_id`) kernel verdicts depend on the guest
    /// CPU count, so it is part of the cache identity.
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

/// The cache key: a hash over the full verdict context.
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

/// The kernel identity a verdict is cached against. Host loads key on the
/// running kernel's uname release; qemu guests have no host-side identity,
/// so an explicit `--kernel-tag` (or `RV_QEMU_KERNEL_TAG`, e.g. the
/// `KERNEL_LABEL` from tools/kernel-baseline.env) is required — without
/// one the cache is disabled rather than silently shared across kernels.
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
    /// Load a cache file, skipping malformed or stale-schema lines (the
    /// cache is disposable by design; a bad line is a warning, not an
    /// error). Entries from other kernel contexts are kept and filtered
    /// at lookup by the full stored context.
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
                            "gap_campaign: verdict cache {}: line {}: skipped ({e})",
                            path.display(),
                            lineno + 1
                        );
                        continue;
                    }
                };
                let key = row.get("key").and_then(|v| v.as_str());
                let verdict = match row.get("verdict").and_then(|v| v.as_str()) {
                    Some("ACCEPT") => KernelVerdict::Accept,
                    Some("REJECT") => KernelVerdict::Reject,
                    _ => continue, // SKIPPED rows are never cached
                };
                let (Some(key), Some(tag), Some(prog_type)) = (
                    key,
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
        // defend against hash collisions: the stored context must match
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
            return; // infrastructure skips are not verdicts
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

    /// Persist the full cache (deterministic key order). The file is
    /// rewritten, not appended, so a load that skipped bad lines heals
    /// the file.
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
                "gap_campaign: cannot write verdict cache {}: {e}",
                self.path.display()
            );
        }
    }
}

/// Open the verdict cache when requested: `None` when disabled (no
/// `--verdict-cache`, or a qemu column without a kernel tag — warned).
fn open_verdict_cache(args: &Args) -> Option<VerdictCache> {
    let path = args.verdict_cache.as_ref()?;
    let tag = match resolve_kernel_tag(args) {
        Some(tag) => tag,
        None => {
            eprintln!(
                "gap_campaign: --verdict-cache disabled: --kernel qemu needs --kernel-tag \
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

/// Map a kernel row onto the oracle's `SideVerdict` axis (for the P2-2
/// finding status model).
fn row_side(row: &KernelRow) -> SideVerdict {
    match row.verdict {
        KernelVerdict::Accept => SideVerdict::Accept,
        KernelVerdict::Reject => SideVerdict::Reject {
            category: ReasonCategory::Other,
        },
        KernelVerdict::Skipped => SideVerdict::Skipped,
    }
}

struct FunnelState<'a> {
    args: &'a Args,
    summary: Summary,
    findings_dir: &'a Path,
    kernel_jsonl_path: &'a Path,
    precision_path: &'a Path,
    kernel_jsonl: String,
    precision_jsonl: String,
    seen: HashMap<Vec<u8>, usize>,
    qemu: Option<QemuBatch>,
    verdict_cache: Option<VerdictCache>,
    start: Instant,
}

impl<'a> FunnelState<'a> {
    fn new(
        args: &'a Args,
        findings_dir: &'a Path,
        kernel_jsonl_path: &'a Path,
        precision_path: &'a Path,
    ) -> Self {
        let qemu = if args.kernel == "qemu" {
            Some(QemuBatch::new(
                args.qemu_dir.clone().unwrap_or_default(),
                args.strict,
            ))
        } else {
            None
        };
        Self {
            args,
            summary: Summary::new(&args.kernel, true),
            findings_dir,
            kernel_jsonl_path,
            precision_path,
            kernel_jsonl: String::new(),
            precision_jsonl: String::new(),
            seen: HashMap::new(),
            qemu,
            verdict_cache: open_verdict_cache(args),
            start: Instant::now(),
        }
    }

    fn runtime_config(&self, cand: &Candidate, record_register_values: bool) -> RuntimeConfig {
        RuntimeConfig {
            prog_type: cand.prog_type,
            maps: cand.maps.clone(),
            privileged: !self.args.strict,
            record_register_values,
            nr_cpu_ids: self.args.nr_cpu_ids,
            ..RuntimeConfig::default()
        }
    }

    fn search_config(&self, cand: &Candidate) -> SearchConfig {
        SearchConfig {
            seed: mix_seed(self.args.seed.wrapping_add(0xABCD), cand.iter as u64),
            ..self.args.search
        }
    }

    /// P2-2 runtime search budget scheduling: once the campaign-wide
    /// wall-clock budget is spent, remaining candidates deterministically
    /// get a baseline-only search (no enumeration, no mutation, no
    /// concolic queries) instead of a silently shortened search.
    fn search_budget_exhausted(&self) -> bool {
        self.args.search_budget_secs > 0.0
            && self.summary.input_search_secs >= self.args.search_budget_secs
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
        let remaining = self.args.search_budget_secs - self.summary.input_search_secs;
        Some(Duration::from_secs_f64(remaining.max(0.0)))
    }

    /// Run the input search, accounting for the KPI/budget clocks.
    fn run_search(&mut self, cand: &Candidate, cfg: &RuntimeConfig) -> SearchResult {
        let budget_exhausted = self.search_budget_exhausted();
        if budget_exhausted {
            self.summary.search_budget_exhausted += 1;
        }
        let search_cfg = if budget_exhausted {
            self.baseline_search(cand)
        } else {
            let mut cfg = self.search_config(cand);
            cfg.time_budget = self.remaining_search_budget();
            cfg
        };
        let started = Instant::now();
        let result = search_runtime(&cand.insns, cfg, &search_cfg);
        self.summary.input_search_secs += started.elapsed().as_secs_f64();
        result
    }

    /// Consult the verdict cache before asking the kernel; new trustworthy
    /// verdicts are inserted back into it.
    fn cached_row(&mut self, cand: &Candidate) -> Option<KernelRow> {
        let cache = self.verdict_cache.as_mut()?;
        cache.lookup(
            self.args.strict,
            self.args.prog_flags.bits(),
            cand.prog_type.name(),
            self.args.nr_cpu_ids,
            &cand.maps,
            &cand.bytes,
        )
    }

    fn cache_row(&mut self, cand: &Candidate, row: &KernelRow) {
        if let Some(cache) = self.verdict_cache.as_mut() {
            cache.insert(
                self.args.strict,
                self.args.prog_flags.bits(),
                self.args.nr_cpu_ids,
                cand,
                row,
            );
        }
    }

    fn process_batch(&mut self, batch: Vec<Candidate>) {
        if batch.is_empty() {
            return;
        }
        // P2-2 verdict hash cache: cached rows never reach the kernel
        // column. The remaining jobs keep their batch order.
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
                        maps: cand.maps_raw.as_ref().map(|s| s.as_bytes().to_vec()),
                        prog_type: Some(cand.prog_type.name().to_string()),
                        prog_flags: Some(prog_flags_spec(self.args.prog_flags)),
                        ..Default::default()
                    };
                    (name, cand.bytes.clone(), meta)
                })
                .collect();
            self.summary.qemu_batches += 1;
            let results = match self.qemu.as_mut() {
                Some(q) => match q.ask_batch(&jobs, true) {
                    Ok(results) => results,
                    Err(e) => {
                        eprintln!("gap_campaign: qemu batch error: {e}");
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
        if let Some(cache) = &self.verdict_cache {
            self.summary.verdict_cache_hits = cache.hits;
            self.summary.verdict_cache_entries = cache.entries.len();
        }
        for (cand, row) in batch.into_iter().zip(rows) {
            if let Some(row) = row {
                self.handle_candidate(cand, row);
            }
        }
    }

    fn handle_candidate(&mut self, cand: Candidate, row: KernelRow) {
        self.summary.programs += 1;
        if !cand.maps.is_empty() {
            self.summary.map_candidates += 1;
        }
        match row.verdict {
            KernelVerdict::Accept => {
                self.summary.kernel_accept += 1;
                self.kernel_jsonl.push_str(&kernel_json_row(
                    &cand,
                    &row,
                    self.args.strict,
                    self.args.prog_flags,
                    self.args.nr_cpu_ids,
                ));
                self.kernel_jsonl.push('\n');

                let mini_accept = mini_accepts(&cand, self.args.nr_cpu_ids);
                if mini_accept {
                    self.summary.mini_accepted += 1;
                } else {
                    self.summary.mini_rejected += 1;
                    self.summary.mini_rejected_kernel_accept += 1;
                }

                let cfg = self.runtime_config(&cand, row.log.is_some());
                let result = self.run_search(&cand, &cfg);
                self.summary.inputs_tried += result.inputs_tried;
                self.summary.note_features(&result.outcome.trace);
                let gap = classify_gap(KernelVerdict::Accept, &result.outcome);
                let kernel_msg = kernel_display_message(&row);

                let mut claim_check: Option<ClaimCheckResult> = None;
                if !matches!(result.outcome.status, RuntimeStatus::Violation(_))
                    && let Some(log) = row.log.as_deref()
                    && let Some(check) = claim_check_for(log, &result, &cand.insns)
                    && check.first_violation().is_some()
                {
                    self.summary.claim_mismatch += 1;
                    claim_check = Some(check);
                }
                // P2-2 finding status model + strengthened signature.
                let status = finding_status(
                    &row_side(&row),
                    &result.outcome,
                    claim_check.is_some(),
                    self.args.prog_flags.bits() & ProgFlags::TEST_REG_INVARIANTS.bits() != 0,
                    row.message.as_deref(),
                );
                if let Some(status) = status {
                    self.summary.bump_status(status.name());
                }
                let signature =
                    finding_signature_of(&result, claim_check.as_ref(), kernel_msg.as_deref());
                if let Some(signature) = &signature {
                    self.summary.bump_signature(signature);
                }
                if let Some(check) = claim_check.as_ref() {
                    let name = format!("claim-mismatch-iter{}", cand.iter);
                    self.write_claim_finding(
                        &cand,
                        &row,
                        &result,
                        gap,
                        kernel_msg.as_deref(),
                        check,
                        &name,
                        status.map(|s| s.name()),
                        signature.as_deref(),
                    );
                    self.summary.findings.push(name);
                }

                match gap {
                    GapVerdict::SoundnessGap | GapVerdict::ModelOnlyViolation => {
                        self.summary.violations += 1;
                        self.summary.kernel_accept_violations += 1;
                        if let Some(v) = result.violation() {
                            *self
                                .summary
                                .by_class
                                .entry(v.class.code().to_string())
                                .or_insert(0) += 1;
                            *self
                                .summary
                                .by_root_cause
                                .entry(v.root_cause.name().to_string())
                                .or_insert(0) += 1;
                        }
                        let name = format!("{}-iter{}", gap.name(), cand.iter);
                        self.write_runtime_finding(
                            &cand,
                            &row,
                            &result,
                            gap,
                            kernel_msg.as_deref(),
                            &name,
                            status.map(|s| s.name()),
                            signature.as_deref(),
                        );
                        self.summary.findings.push(name);
                    }
                    GapVerdict::NoGapFound => {
                        self.summary.kernel_accept_no_gap += 1;
                        self.summary.no_gap_found += 1;
                    }
                    GapVerdict::Unsupported => {
                        self.summary.kernel_accept_unsupported += 1;
                        self.summary.unsupported += 1;
                    }
                    GapVerdict::Inconclusive => {
                        self.summary.kernel_accept_inconclusive += 1;
                        self.summary.inconclusive += 1;
                    }
                    GapVerdict::KernelRejectSafe => {}
                }
            }
            KernelVerdict::Reject => {
                self.summary.kernel_reject += 1;
                self.kernel_jsonl.push_str(&kernel_json_row(
                    &cand,
                    &row,
                    self.args.strict,
                    self.args.prog_flags,
                    self.args.nr_cpu_ids,
                ));
                self.kernel_jsonl.push('\n');

                let cfg = self.runtime_config(&cand, false);
                let mut search_cfg = self.search_config(&cand);
                search_cfg.max_enum_inputs = 0;
                search_cfg.fuzz_iters = 0;
                search_cfg.time_budget = self.remaining_search_budget();
                let started = Instant::now();
                let result = search_runtime(&cand.insns, &cfg, &search_cfg);
                self.summary.input_search_secs += started.elapsed().as_secs_f64();
                self.summary.inputs_tried += result.inputs_tried;
                self.summary.note_features(&result.outcome.trace);
                let status = finding_status(
                    &row_side(&row),
                    &result.outcome,
                    false,
                    self.args.prog_flags.bits() & ProgFlags::TEST_REG_INVARIANTS.bits() != 0,
                    row.message.as_deref(),
                );
                if let Some(status) = status {
                    self.summary.bump_status(status.name());
                }
                if matches!(result.outcome.status, RuntimeStatus::Clean) {
                    self.summary.kernel_reject_runtime_safe += 1;
                    self.precision_jsonl
                        .push_str(&precision_row_json(&cand, &row));
                    self.precision_jsonl.push('\n');
                } else if matches!(result.outcome.status, RuntimeStatus::Violation(_)) {
                    self.summary.kernel_reject_runtime_violation += 1;
                } else {
                    self.summary.kernel_reject_baseline_skipped += 1;
                }
            }
            KernelVerdict::Skipped => {
                self.summary.kernel_skipped += 1;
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
        name: &str,
        status: Option<&'static str>,
        signature: Option<&str>,
    ) {
        let triage = Triage {
            status,
            signature,
            replay: false,
        };
        let dir = self.findings_dir.join(name);
        let text = render_text_with_claim(
            name,
            verdict,
            Confirmation::ModelOnly,
            KernelVerdict::Accept,
            kernel_message,
            result,
            None,
            triage,
        );
        let json = render_json_with_claim(
            name,
            verdict,
            Confirmation::ModelOnly,
            KernelVerdict::Accept,
            kernel_message,
            result,
            None,
            triage,
        );
        let _ = fs::create_dir_all(&dir);
        let _ = fs::write(dir.join("prog.bin"), &cand.bytes);
        write_finding_maps(&dir, &cand.maps);
        let _ = fs::write(dir.join("prog.dump"), dump_program(&cand.insns));
        let _ = fs::write(dir.join("report.txt"), text);
        let _ = fs::write(dir.join("report.json"), json);
        if let Some(input) = &result.violating_input {
            let _ = fs::write(dir.join("input.json"), input_to_json(input));
        }
        if let Some(log) = &row.log {
            let _ = fs::write(dir.join("kernel.log"), log);
        }
        let _ = fs::write(
            dir.join("meta.json"),
            serde_json::json!({
                "source": cand.source_name.as_str(),
                "prog_type": cand.prog_type.name(),
                "kernel": "accept",
                "kernel_first": true,
                "funnel": "kernel-first",
                "status": status,
                "signature": signature,
                "class": result.violation().map(|v| v.class.code()),
                "root_cause": result.violation().map(|v| v.root_cause.name()),
                "confirmation": Confirmation::ModelOnly.name(),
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
        name: &str,
        status: Option<&'static str>,
        signature: Option<&str>,
    ) {
        let triage = Triage {
            status,
            signature,
            replay: false,
        };
        let dir = self.findings_dir.join(name);
        let text = render_text_with_claim(
            name,
            verdict,
            Confirmation::ModelOnly,
            KernelVerdict::Accept,
            kernel_message,
            result,
            Some(check),
            triage,
        );
        let json = render_json_with_claim(
            name,
            verdict,
            Confirmation::ModelOnly,
            KernelVerdict::Accept,
            kernel_message,
            result,
            Some(check),
            triage,
        );
        let _ = fs::create_dir_all(&dir);
        let _ = fs::write(dir.join("prog.bin"), &cand.bytes);
        write_finding_maps(&dir, &cand.maps);
        let _ = fs::write(dir.join("prog.dump"), dump_program(&cand.insns));
        let _ = fs::write(dir.join("report.txt"), text);
        let _ = fs::write(dir.join("report.json"), json);
        if let Some(log) = &row.log {
            let _ = fs::write(dir.join("kernel.log"), log);
        }
        let _ = fs::write(
            dir.join("meta.json"),
            serde_json::json!({
                "source": cand.source_name.as_str(),
                "prog_type": cand.prog_type.name(),
                "kernel": "accept",
                "kernel_first": true,
                "funnel": "kernel-first",
                "status": status,
                "signature": signature,
                "verdict": "VerifierClaimViolation",
                "claim_mismatch": true,
                "confirmation": Confirmation::ModelOnly.name(),
            })
            .to_string(),
        );
    }

    fn finalize(mut self) -> Summary {
        let mut retries = 0usize;
        if let Some(q) = self.qemu.as_mut() {
            if let Err(e) = q.flush() {
                eprintln!("gap_campaign: qemu flush error: {e}");
            }
            retries = q.retries();
        }
        self.qemu = None;
        self.summary.qemu_batch_retries = retries;
        if let Some(cache) = &self.verdict_cache {
            cache.save();
            self.summary.verdict_cache_hits = cache.hits;
            self.summary.verdict_cache_entries = cache.entries.len();
        }
        let _ = fs::write(self.kernel_jsonl_path, &self.kernel_jsonl);
        let _ = fs::write(self.precision_path, &self.precision_jsonl);
        let elapsed = self.start.elapsed().as_secs_f64();
        if !self.args.quiet && self.args.iters >= 100 {
            eprintln!(
                "gap_campaign: kernel-first done in {:.1}s (programs={}, kernel_accept={}, violations={})",
                elapsed, self.summary.programs, self.summary.kernel_accept, self.summary.violations
            );
        }
        self.summary
    }
}

fn finish_campaign(args: &Args, summary: &Summary) {
    let summary_json = summary.to_json(args.seed, args.iters, args.nr_cpu_ids);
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

fn run_legacy(args: &Args) {
    let gen_cfg = GenConfig {
        min_len: args.min_len,
        max_len: args.max_len,
    };
    let mut summary = Summary::new(&args.kernel, false);
    let findings_dir = args.out_dir.join("findings");
    if let Err(e) = fs::create_dir_all(&findings_dir) {
        eprintln!("error: cannot create {}: {e}", findings_dir.display());
        process::exit(2);
    }

    for iter in 0..args.iters {
        let Some(cand) = make_campaign_candidate(args, iter, &gen_cfg) else {
            continue;
        };
        let bytes = &cand.bytes;
        let decoded = &cand.insns;
        summary.programs += 1;
        if !cand.maps.is_empty() {
            summary.map_candidates += 1;
        }
        let cfg = RuntimeConfig {
            prog_type: cand.prog_type,
            maps: cand.maps.clone(),
            privileged: !args.strict,
            nr_cpu_ids: args.nr_cpu_ids,
            ..RuntimeConfig::default()
        };

        // mini prefilter: only programs the abstract axis accepts are
        // candidates for a verifier↔execution gap. Map-using candidates
        // register the same GenMeta map registry as the runtime/kernel
        // columns (#204).
        let mut env = BpfVerifierEnv::new();
        for (fd, info) in &cand.maps {
            env.register_map(*fd, *info);
        }
        env.set_prog_type(cand.prog_type);
        env.set_nr_cpu_ids(args.nr_cpu_ids);
        if env.setup_prog_bytes(bytes).is_err() {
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

        // P2-2 budget scheduling: once the campaign-wide search budget is
        // spent, remaining candidates get a deterministic baseline-only
        // search instead of a silently shortened one.
        let budget_exhausted =
            args.search_budget_secs > 0.0 && summary.input_search_secs >= args.search_budget_secs;
        if budget_exhausted {
            summary.search_budget_exhausted += 1;
        }
        let remaining_budget = if args.search_budget_secs > 0.0 {
            Some(Duration::from_secs_f64(
                (args.search_budget_secs - summary.input_search_secs).max(0.0),
            ))
        } else {
            None
        };
        let search_cfg = if budget_exhausted {
            SearchConfig {
                seed: mix_seed(args.seed.wrapping_add(0xABCD), iter as u64),
                max_enum_inputs: 0,
                fuzz_iters: 0,
                concolic: false,
                max_smt_queries: 0,
                ..args.search
            }
        } else {
            SearchConfig {
                seed: mix_seed(args.seed.wrapping_add(0xABCD), iter as u64),
                time_budget: remaining_budget,
                ..args.search
            }
        };
        let started = Instant::now();
        let result = search_runtime(decoded, &cfg, &search_cfg);
        summary.input_search_secs += started.elapsed().as_secs_f64();
        summary.inputs_tried += result.inputs_tried;
        summary.note_features(&result.outcome.trace);

        // kernel column (optional)
        let (kernel, kernel_message, kernel_log) = if args.kernel == "host" {
            let opts = LoadOptions {
                log_level: 1,
                prog_type: cand.prog_type.id(),
                prog_flags: args.prog_flags,
                expected_attach_type: None,
            };
            let (outcome, log) = load_with_kernel_maps_opts(bytes, &cand.maps, opts);
            let log = nonempty_log(Some(log));
            match outcome {
                KernelOutcome::Accept => {
                    summary.kernel_accept += 1;
                    (KernelVerdict::Accept, None, log)
                }
                KernelOutcome::Reject {
                    insn_idx, message, ..
                } => {
                    summary.kernel_reject += 1;
                    (
                        KernelVerdict::Reject,
                        Some(format!("insn {insn_idx}: {message}")),
                        log,
                    )
                }
                KernelOutcome::Privilege => {
                    summary.kernel_skipped += 1;
                    (
                        KernelVerdict::Skipped,
                        Some("EPERM (privilege)".to_string()),
                        None,
                    )
                }
                KernelOutcome::NoErrorLine { errno } => {
                    summary.kernel_skipped += 1;
                    (KernelVerdict::Skipped, Some(format!("errno {errno}")), log)
                }
                KernelOutcome::InvalidProgram => {
                    summary.kernel_skipped += 1;
                    (
                        KernelVerdict::Skipped,
                        Some("invalid program".to_string()),
                        None,
                    )
                }
            }
        } else {
            summary.kernel_skipped += 1;
            (
                KernelVerdict::Skipped,
                Some("kernel column disabled".to_string()),
                None,
            )
        };

        // P2-2 finding status model + strengthened signature. The legacy
        // funnel has no claim oracle, so `claim_mismatch` is false here.
        let kernel_side = match kernel {
            KernelVerdict::Accept => SideVerdict::Accept,
            KernelVerdict::Reject => SideVerdict::Reject {
                category: ReasonCategory::Other,
            },
            KernelVerdict::Skipped => SideVerdict::Skipped,
        };
        let status = finding_status(
            &kernel_side,
            &result.outcome,
            false,
            args.prog_flags.bits() & ProgFlags::TEST_REG_INVARIANTS.bits() != 0,
            kernel_message.as_deref(),
        );
        if let Some(status) = status {
            summary.bump_status(status.name());
        }
        let signature = finding_signature_of(&result, None, kernel_message.as_deref());
        if let Some(signature) = &signature {
            summary.bump_signature(signature);
        }

        let verdict = classify_gap(kernel, &result.outcome);
        match verdict {
            GapVerdict::NoGapFound => {
                summary.no_gap_found += 1;
                if matches!(kernel, KernelVerdict::Accept) {
                    summary.kernel_accept_no_gap += 1;
                }
            }
            GapVerdict::Unsupported => {
                summary.unsupported += 1;
                if matches!(kernel, KernelVerdict::Accept) {
                    summary.kernel_accept_unsupported += 1;
                }
            }
            GapVerdict::Inconclusive => {
                summary.inconclusive += 1;
                if matches!(kernel, KernelVerdict::Accept) {
                    summary.kernel_accept_inconclusive += 1;
                }
            }
            GapVerdict::KernelRejectSafe => {
                // legacy summaries previously always reported 0 here; the
                // P2-2 status cross-check needs the true count
                summary.kernel_reject_runtime_safe += 1;
            }
            GapVerdict::SoundnessGap | GapVerdict::ModelOnlyViolation => {
                summary.violations += 1;
                if matches!(verdict, GapVerdict::SoundnessGap)
                    && matches!(kernel, KernelVerdict::Accept)
                {
                    summary.kernel_accept_violations += 1;
                }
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
                let triage = Triage {
                    status: status.map(|s| s.name()),
                    signature: signature.as_deref(),
                    replay: false,
                };
                let text = render_text_with_claim(
                    &name,
                    verdict,
                    Confirmation::ModelOnly,
                    kernel,
                    kernel_message.as_deref(),
                    &result,
                    None,
                    triage,
                );
                let json = render_json_with_claim(
                    &name,
                    verdict,
                    Confirmation::ModelOnly,
                    kernel,
                    kernel_message.as_deref(),
                    &result,
                    None,
                    triage,
                );
                let _ = fs::create_dir_all(&dir);
                let _ = fs::write(dir.join("prog.bin"), bytes);
                write_finding_maps(&dir, &cand.maps);
                let _ = fs::write(dir.join("prog.dump"), dump_program(decoded));
                let _ = fs::write(dir.join("report.txt"), text);
                let _ = fs::write(dir.join("report.json"), json);
                if let Some(input) = &result.violating_input {
                    let _ = fs::write(dir.join("input.json"), input_to_json(input));
                }
                if let Some(log) = &kernel_log {
                    let _ = fs::write(dir.join("kernel.log"), log);
                }
                let _ = fs::write(
                    dir.join("meta.json"),
                    serde_json::json!({
                        "source": cand.source_name.as_str(),
                        "prog_type": cand.prog_type.name(),
                        "kernel": "skipped-or-host",
                        "kernel_first": false,
                        "funnel": "legacy",
                        "status": status.map(|s| s.name()),
                        "signature": signature.as_deref(),
                        "class": result.violation().map(|v| v.class.code()),
                        "root_cause": result.violation().map(|v| v.root_cause.name()),
                        "confirmation": Confirmation::ModelOnly.name(),
                        "claim_mismatch": false,
                    })
                    .to_string(),
                );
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

    finish_campaign(args, &summary);
}

fn run_kernel_first(args: &Args) {
    let findings_dir = args.out_dir.join("findings");
    if let Err(e) = fs::create_dir_all(&findings_dir) {
        eprintln!("error: cannot create {}: {e}", findings_dir.display());
        process::exit(2);
    }
    let kernel_jsonl_path = args.out_dir.join("kernel.jsonl");
    let precision_path = args.out_dir.join("precision-candidates.jsonl");
    let gen_cfg = GenConfig {
        min_len: args.min_len,
        max_len: args.max_len,
    };
    let mut state = FunnelState::new(args, &findings_dir, &kernel_jsonl_path, &precision_path);
    let mut pending: Vec<Candidate> = Vec::with_capacity(QEMU_BATCH);

    for iter in 0..args.iters {
        let Some(cand) = make_campaign_candidate(args, iter, &gen_cfg) else {
            continue;
        };
        if state.seen.contains_key(&cand.bytes) {
            state.summary.deduped += 1;
            continue;
        }
        state.seen.insert(cand.bytes.clone(), cand.iter);
        pending.push(cand);
        if pending.len() >= QEMU_BATCH {
            state.process_batch(std::mem::take(&mut pending));
        }
        if !args.quiet && args.iters >= 100 && iter % (args.iters / 10).max(1) == 0 {
            eprintln!(
                "gap_campaign: {}/{} (kernel_accept={}, violations={})",
                iter + 1,
                args.iters,
                state.summary.kernel_accept,
                state.summary.violations
            );
        }
    }
    if !pending.is_empty() {
        state.process_batch(pending);
    }
    let summary = state.finalize();
    finish_campaign(args, &summary);
}

fn run() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}\n\n{}", usage());
            process::exit(3);
        }
    };

    if args.kernel == "qemu"
        && let Err(e) = check_qemu_share(args.qemu_dir.as_deref())
    {
        eprintln!("error: {e}");
        process::exit(2);
    }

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

    if args.kernel_first_effective() {
        run_kernel_first(&args);
    } else {
        run_legacy(&args);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn args(argv: &[&str]) -> Result<Args, String> {
        let owned: Vec<String> = argv.iter().map(|s| s.to_string()).collect();
        parse_args_from(&owned)
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rv-gap-campaign-{name}-{}", process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn kernel_first_without_kernel_is_usage_error() {
        assert!(args(&["--kernel-first", "--iters", "1"]).is_err());
    }

    #[test]
    fn qemu_implies_kernel_first_but_host_does_not() {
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
        let a = args(&["--kernel", "qemu", "--iters", "1"]).unwrap();
        assert!(a.kernel_first_effective());
        let a = args(&["--kernel", "host", "--iters", "1"]).unwrap();
        assert!(!a.kernel_first_effective());
        let a = args(&["--kernel", "host", "--kernel-first", "--iters", "1"]).unwrap();
        assert!(a.kernel_first_effective());
        assert!(!args(&["--iters", "1"]).unwrap().kernel_first_effective());
    }

    #[test]
    fn flags_parse_and_reject_unknown() {
        let a = args(&["--flags", "rnd-hi32,reg-invariants", "--iters", "1"]).unwrap();
        assert_eq!(a.prog_flags.bits(), (1 << 2) | (1 << 7));
        assert!(args(&["--flags", "bogus", "--iters", "1"]).is_err());
    }

    #[test]
    fn concolic_search_flags_parse() {
        let a = args(&[
            "--no-concolic",
            "--no-smt",
            "--max-smt-queries",
            "2",
            "--iters",
            "1",
        ])
        .unwrap();
        assert!(!a.search.concolic);
        assert!(!a.search.use_smt);
        assert_eq!(a.search.max_smt_queries, 2);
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
        let bytes: Vec<u8> = insns.iter().flat_map(encode).collect();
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

    fn seeded_state<'a>(
        a: &'a Args,
        findings: &'a Path,
        kernel_out: &'a Path,
        precision: &'a Path,
        candidates: &[Candidate],
    ) -> FunnelState<'a> {
        let mut state = FunnelState::new(a, findings, kernel_out, precision);
        let tag = resolve_kernel_tag(a).expect("host kernel tag");
        let cache = state.verdict_cache.as_mut().expect("cache open");
        for cand in candidates {
            let key = verdict_cache_key(
                &tag,
                a.strict,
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
                    strict: a.strict,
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
            "--kernel-first",
            "--verdict-cache",
            "/tmp/vc.jsonl",
            "--kernel-tag",
            "bpf-next-7.4.0-rc7",
            "--search-budget-secs",
            "12.5",
            "--iters",
            "1",
        ])
        .unwrap();
        assert_eq!(a.verdict_cache, Some(PathBuf::from("/tmp/vc.jsonl")));
        assert_eq!(a.kernel_tag.as_deref(), Some("bpf-next-7.4.0-rc7"));
        assert!((a.search_budget_secs - 12.5).abs() < f64::EPSILON);
        // the cache needs the kernel-first funnel
        assert!(
            args(&["--verdict-cache", "/tmp/vc.jsonl", "--iters", "1"]).is_err(),
            "--verdict-cache without --kernel-first must be a usage error"
        );
        assert!(args(&["--search-budget-secs", "-1", "--iters", "1"]).is_err());
        assert!(args(&["--search-budget-secs", "bogus", "--iters", "1"]).is_err());
    }

    /// P2-2 verdict hash cache: a cached (ACCEPT/REJECT) row serves the
    /// kernel column without any bpf() syscall, is counted, and is
    /// persisted in a deterministic file format.
    #[test]
    fn verdict_cache_serves_rows_and_persists() {
        let dir = scratch("vcache");
        let cache_path = dir.join("cache.jsonl");
        let findings = dir.join("findings");
        fs::create_dir_all(&findings).unwrap();
        let a = args(&[
            "--kernel",
            "host",
            "--kernel-first",
            "--verdict-cache",
            cache_path.to_str().unwrap(),
            "--iters",
            "1",
            "--out-dir",
            dir.to_str().unwrap(),
            "--quiet",
        ])
        .unwrap();
        let cand = safe_candidate("gen-1-0", 0);
        let kernel_out = dir.join("kernel.jsonl");
        let precision = dir.join("precision.jsonl");
        let mut state = seeded_state(
            &a,
            &findings,
            &kernel_out,
            &precision,
            std::slice::from_ref(&cand),
        );
        state.process_batch(vec![cand]);
        assert_eq!(state.summary.programs, 1);
        assert_eq!(state.summary.kernel_accept, 1, "cached ACCEPT row used");
        assert_eq!(state.summary.verdict_cache_hits, 1);
        let summary = state.finalize();
        assert_eq!(summary.verdict_cache_entries, 1);
        let text = fs::read_to_string(&cache_path).unwrap();
        assert!(text.contains("\"verdict\":\"ACCEPT\""), "{text}");
        assert!(text.contains("\"kernel_tag\""), "{text}");
        let row: serde_json::Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
        assert!(row["key"].as_str().unwrap().starts_with("0x"));
        assert_eq!(row["strict"], false);
        assert_eq!(row["prog_type"], ProgType::SocketFilter.name());
        let json: serde_json::Value = serde_json::from_str(&summary.to_json(1, 1, 1)).unwrap();
        assert_eq!(json["verdict_cache_hits"], 1);
        assert_eq!(json["verdict_cache_entries"], 1);
    }

    /// P2-2 runtime search budget scheduling: once the wall-clock budget
    /// is spent, the next candidate gets a baseline-only search and the
    /// counter records it.
    #[test]
    fn search_budget_downgrades_remaining_candidates() {
        let dir = scratch("budget");
        let cache_path = dir.join("cache.jsonl");
        let findings = dir.join("findings");
        fs::create_dir_all(&findings).unwrap();
        let a = args(&[
            "--kernel",
            "host",
            "--kernel-first",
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
            dir.to_str().unwrap(),
            "--quiet",
        ])
        .unwrap();
        let first = safe_candidate("gen-1-0", 0);
        let second = safe_candidate("gen-1-1", 1);
        let kernel_out = dir.join("kernel.jsonl");
        let precision = dir.join("precision.jsonl");
        let mut state = seeded_state(
            &a,
            &findings,
            &kernel_out,
            &precision,
            &[first.clone(), second.clone()],
        );
        state.process_batch(vec![first]);
        let after_first = state.summary.inputs_tried;
        assert!(after_first > 0);
        state.process_batch(vec![second]);
        assert_eq!(state.summary.search_budget_exhausted, 1);
        // the downgraded candidate ran the baseline only
        assert_eq!(state.summary.inputs_tried - after_first, 1);
    }

    /// #204: generated candidates carry the generator's GenMeta map
    /// metadata into the runtime config and the maps sidecar JSON.
    #[test]
    fn generated_map_idiom_carries_gen_meta_into_runtime_config() {
        let dir = scratch("gen-maps");
        let a = args(&[
            "--iters",
            "1",
            "--out-dir",
            dir.to_str().unwrap(),
            "--quiet",
        ])
        .unwrap();
        let gen_cfg = GenConfig {
            min_len: a.min_len,
            max_len: a.max_len,
        };
        let mut found = None;
        for iter in 0..200 {
            let cand = make_campaign_candidate(&a, iter, &gen_cfg).unwrap();
            if !cand.maps.is_empty() {
                found = Some(cand);
                break;
            }
        }
        let cand = found.expect("generator never chose a map idiom in 200 iterations");
        let raw = cand.maps_raw.as_deref().expect("map sidecar JSON");
        assert_eq!(rand_verifier::env::parse_maps_json(raw).unwrap(), cand.maps);
        let findings = dir.join("findings");
        fs::create_dir_all(&findings).unwrap();
        let kernel_out = dir.join("kernel.jsonl");
        let precision = dir.join("precision.jsonl");
        let state = FunnelState::new(&a, &findings, &kernel_out, &precision);
        let cfg = state.runtime_config(&cand, false);
        assert_eq!(cfg.maps, cand.maps);
    }

    /// #204: finding artifacts written by the campaign carry maps.json and
    /// gap_find's sidecar lookup reloads it from prog.bin.
    #[test]
    fn finding_artifact_carries_maps_json() {
        let dir = scratch("finding-maps");
        let findings = dir.join("findings");
        fs::create_dir_all(&findings).unwrap();
        let a = args(&[
            "--iters",
            "1",
            "--out-dir",
            dir.to_str().unwrap(),
            "--quiet",
        ])
        .unwrap();
        let mut cand = safe_candidate("gen-1-0", 0);
        cand.maps = HashMap::from([(1, MapInfo::array_default())]);
        cand.maps_raw = Some(maps_to_sidecar_json(&cand.maps));
        let kernel_out = dir.join("kernel.jsonl");
        let precision = dir.join("precision.jsonl");
        let state = FunnelState::new(&a, &findings, &kernel_out, &precision);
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
            "finding-x",
            None,
            None,
        );
        let fdir = findings.join("finding-x");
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
    fn summary_json_has_legacy_and_funnel_fields() {
        let mut s = Summary::new("host", true);
        s.programs = 1;
        s.kernel_accept = 1;
        let text = s.to_json(7, 1, 1);
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["seed"], 7);
        assert_eq!(v["funnel"], "kernel-first");
        assert_eq!(v["kernel"], "host");
        assert_eq!(v["kernel_first"], true);
        for key in [
            "programs",
            "mini_rejected",
            "mini_accepted",
            "kernel_accept",
            "kernel_reject",
            "kernel_skipped",
            "no_gap_found",
            "violations",
            "unsupported",
            "inconclusive",
            "inputs_tried",
            "by_class",
            "by_root_cause",
            "findings",
            "kernel_accept_violations",
            "kernel_accept_no_gap",
            "kernel_accept_unsupported",
            "kernel_accept_inconclusive",
            "kernel_reject_runtime_safe",
            "kernel_reject_runtime_violation",
            "kernel_reject_baseline_skipped",
            "mini_rejected_kernel_accept",
            "claim_mismatch",
            "deduped",
            "by_status",
            "by_signature",
            "kpi",
            "input_search_secs",
            "verdict_cache_hits",
            "verdict_cache_entries",
            "search_budget_exhausted",
        ] {
            assert!(v.get(key).is_some(), "missing {key}");
        }
        // the KPI block carries the P2-2 metric keys
        for key in [
            "kernel_accept_yield",
            "runtime_violation_yield",
            "feature_coverage",
            "input_search_secs",
            "input_search_ms_per_candidate",
            "confirmation_ratio",
            "false_positive_rate",
        ] {
            assert!(v["kpi"].get(key).is_some(), "missing kpi.{key}");
        }
    }
}
