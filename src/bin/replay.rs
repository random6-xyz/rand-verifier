//! replay — replay a labelled verifier corpus across the kernel, mini and
//! the independent spec (#139).
//!
//! The corpus is the (legacy) verifier selftests extracted by
//! `tools/selftest_corpus.py`: every case carries the kernel's expected
//! verdict (`.result`), optionally the unprivileged expectation
//! (`.result_unpriv`) and the prog type. The replay compares:
//!
//! - **kernel**: the selftest expectation, or a recorded kernel column
//!   (`--kernel-column`, produced against the pinned bpf-next image),
//! - **mini**: rand-verifier's abstract verifier,
//! - **spec**: the independent safety spec (accept / reject / inconclusive),
//! - **concrete**: the witness interpreter (via the mini pipeline).
//!
//! Each case is classified exactly like a campaign program (`oracle::classify_env`),
//! so whitelists, surface gaps and the precision/soundness matrix stay in
//! lockstep with the fuzzer.
//!
//! Usage:
//!
//! ```sh
//! cargo run --release --bin replay -- \
//!     --manifest lab/selftest-corpus/manifest.jsonl \
//!     --programs lab/selftest-corpus/programs \
//!     --json /tmp/replay.json
//!
//! cargo run --release --bin replay -- \
//!     --manifest ... --programs ... \
//!     --baseline tools/replay-baseline.json --gate
//! ```

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use rand_verifier::diff::SideVerdict;
use rand_verifier::env::{BpfVerifierEnv, DEFAULT_NR_CPU_IDS, MapInfo, MapType, parse_nr_cpu_ids};
use rand_verifier::error::Verdict;
use rand_verifier::fuzz::oracle::{
    Finding, SurfaceGapKind, classify_env_with_gap, surface_gap_kind,
};
use rand_verifier::klog::ReasonCategory;
use rand_verifier::krun::referenced_map_fds;
use rand_verifier::prog_type::ProgType;
use rand_verifier::spec::{SpecVerdict, verify_spec_with_cpus};

#[derive(serde::Deserialize)]
struct Row {
    id: String,
    name: String,
    file: String,
    expected: String,
    #[serde(default)]
    errstr: Option<String>,
    #[serde(default)]
    result_unpriv: Option<String>,
    #[serde(default)]
    prog_type: Option<String>,
    /// Selftest fixup names (e.g. `fixup_map_array_48b`) — used to give
    /// the models the real map type/sizes instead of `array_default()`.
    #[serde(default)]
    fixups: Vec<String>,
}

#[derive(serde::Deserialize)]
struct KernelColumnRow {
    id: String,
    verdict: String,
    #[serde(default)]
    message: Option<String>,
    kernel_commit: String,
    kernel_version: String,
    kernel_release: String,
    /// Optional modeled CPU count of the kernel-column guest (#203):
    /// helper 8 (`bpf_get_smp_processor_id`) verdicts depend on it.
    #[serde(default)]
    nr_cpu_ids: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct KernelProvenance {
    commit: String,
    version: String,
    release: String,
}

impl KernelProvenance {
    fn as_json(&self) -> serde_json::Value {
        serde_json::json!({
            "kernel_commit": self.commit,
            "kernel_version": self.version,
            "kernel_release": self.release,
        })
    }
}

#[derive(Debug)]
struct KernelColumn {
    rows: HashMap<String, (String, Option<String>)>,
    provenance: KernelProvenance,
    /// Optional `nr_cpu_ids` recorded on the kernel-column rows (#203).
    nr_cpu_ids: Option<u32>,
}

struct Args {
    manifest: PathBuf,
    programs: PathBuf,
    kernel_column: Option<PathBuf>,
    baseline: Option<PathBuf>,
    json_out: Option<PathBuf>,
    gate: bool,
    write_baseline: bool,
    strict: bool,
    only_file: Option<String>,
    quiet: bool,
    /// Modeled kernel `nr_cpu_ids` (#203): explicit flag, else
    /// `RV_NR_CPU_IDS`, else the kernel column's recorded value, else 1.
    nr_cpu_ids: Option<u32>,
}

fn main() {
    let args = parse_args();
    let rows = read_manifest(&args.manifest);
    let column = args.kernel_column.as_ref().map(|p| read_kernel_column(p));
    let nr_cpu_ids = args
        .nr_cpu_ids
        .or_else(|| {
            env::var("RV_NR_CPU_IDS")
                .ok()
                .and_then(|v| parse_nr_cpu_ids(&v))
        })
        .or_else(|| column.as_ref().and_then(|c| c.nr_cpu_ids))
        .unwrap_or(DEFAULT_NR_CPU_IDS);

    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut agreement: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut per_file: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut cases = Vec::new();
    let mut findings = BTreeSet::new();
    let mut surface: BTreeMap<String, usize> = BTreeMap::new();

    for row in &rows {
        if let Some(only) = &args.only_file
            && !row.file.contains(only.as_str())
        {
            continue;
        }
        let path = args.programs.join(format!("{}.bin", row.id));
        let Ok(bytes) = fs::read(&path) else {
            *counts.entry("missing").or_insert(0) += 1;
            continue;
        };
        let entry = per_file.entry(row.file.clone()).or_insert((0, 0));
        entry.0 += 1;

        let prog_type = prog_type_of(row);
        if let Some(kind) = unsupported_prog_type(prog_type) {
            *counts.entry(Finding::SurfaceGap.name()).or_insert(0) += 1;
            *surface.entry(kind.name().to_string()).or_insert(0) += 1;
            cases.push(serde_json::json!({
                "id": row.id,
                "name": row.name,
                "file": row.file,
                "expected": row.expected,
                "prog_type": row.prog_type,
                "finding": Finding::SurfaceGap.name(),
                "surface_gap": kind.name(),
            }));
            continue;
        }

        let mut env = BpfVerifierEnv::new();
        env.set_prog_type(prog_type);
        env.set_nr_cpu_ids(nr_cpu_ids);
        register_maps(&mut env, &path, &bytes, &row.fixups);
        if let Err(err) = env.setup_prog_bytes(&bytes) {
            let message = format!("{err:#}");
            let kind = surface_gap_kind(&message).unwrap_or(SurfaceGapKind::Other);
            *counts.entry(Finding::SurfaceGap.name()).or_insert(0) += 1;
            *surface.entry(kind.name().to_string()).or_insert(0) += 1;
            cases.push(serde_json::json!({
                "id": row.id,
                "name": row.name,
                "file": row.file,
                "expected": row.expected,
                "prog_type": row.prog_type,
                "mini": "SKIPPED",
                "spec": "SKIPPED",
                "finding": Finding::SurfaceGap.name(),
                "surface_gap": kind.name(),
                "detail": message,
            }));
            continue;
        }

        let mini = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| env.verify()));
        let (mini_side, mini_reason) = match mini {
            Ok(Ok(Verdict::Safe)) => (SideVerdict::Accept, None),
            Ok(Ok(Verdict::Unsafe(failure))) => (
                SideVerdict::Reject {
                    category: rand_verifier::diff::categorize_mini_reason(&failure),
                },
                Some(failure.message),
            ),
            Ok(Err(err)) => {
                *counts.entry("mini-error").or_insert(0) += 1;
                cases.push(serde_json::json!({
                    "id": row.id,
                    "name": row.name,
                    "file": row.file,
                    "finding": "mini-error",
                    "detail": format!("{err:#}"),
                }));
                continue;
            }
            Err(_) => {
                *counts.entry("mini-panic").or_insert(0) += 1;
                cases.push(serde_json::json!({
                    "id": row.id,
                    "name": row.name,
                    "file": row.file,
                    "finding": "mini-panic",
                }));
                continue;
            }
        };

        let (kernel_side, kernel_reason) = match &column {
            Some(column) => match column.rows.get(&row.id) {
                Some((verdict, message)) => {
                    (verdict_of(verdict, message.as_deref()), message.clone())
                }
                // a column that does not cover this case falls back to the
                // expectation (recorded columns may be filtered)
                None => (
                    verdict_of(&row.expected, row.errstr.as_deref()),
                    row.errstr.clone(),
                ),
            },
            None => (
                verdict_of(&row.expected, row.errstr.as_deref()),
                row.errstr.clone(),
            ),
        };

        // raw two-axis agreement (independent of the oracle precedence):
        // this is the number that moves when a model learns a surface.
        let kernel_accepts = matches!(kernel_side, SideVerdict::Accept);
        let mini_accepts = matches!(mini_side, SideVerdict::Accept);
        let agreement_label = match (mini_accepts, kernel_accepts) {
            (true, true) => "agree-accept",
            (false, false) => "agree-reject",
            (false, true) => "rv-overstrict",
            (true, false) => "rv-unsound",
        };
        *agreement.entry(agreement_label).or_insert(0) += 1;

        let spec_verdict =
            verify_spec_with_cpus(env.program_insns(), env.maps(), prog_type, env.nr_cpu_ids());
        let (spec_label, spec_reason) = match &spec_verdict {
            SpecVerdict::Accept => ("ACCEPT", None),
            SpecVerdict::Reject(f) => ("REJECT", Some(f.message.clone())),
            SpecVerdict::Inconclusive => ("INCONCLUSIVE", None),
        };
        let (finding, gap) = classify_env_with_gap(
            &env,
            &row.name,
            &mini_side,
            mini_reason.as_deref(),
            &kernel_side,
            kernel_reason.as_deref(),
            args.strict,
        );
        *counts.entry(finding.name()).or_insert(0) += 1;
        if let Some(kind) = gap {
            *surface.entry(kind.name().to_string()).or_insert(0) += 1;
        }
        if finding.is_finding() {
            findings.insert(row.id.clone());
            entry.1 += 1;
        }
        cases.push(serde_json::json!({
            "id": row.id,
            "name": row.name,
            "file": row.file,
            "expected": row.expected,
            "prog_type": row.prog_type,
            "errstr": row.errstr,
            "result_unpriv": row.result_unpriv,
            "kernel": side_name(&kernel_side),
            "kernel_reason": kernel_reason,
            "mini": side_name(&mini_side),
            "mini_reason": mini_reason,
            "concrete": env.concrete_report_text(),
            "spec": spec_label,
            "spec_reason": spec_reason,
            "finding": finding.name(),
            "surface_gap": gap.map(|kind| kind.name()),
        }));
    }

    print_summary(&agreement, &counts, &per_file, &surface, args.quiet);
    if let Some(column) = &column {
        println!(
            "\nkernel column provenance: commit={} release={} version={} nr_cpu_ids={}",
            column.provenance.commit,
            column.provenance.release,
            column.provenance.version,
            column
                .nr_cpu_ids
                .map(|n| n.to_string())
                .unwrap_or_else(|| "-".to_string())
        );
    }

    if let Some(path) = &args.json_out {
        let report = serde_json::json!({
            "generated_by": "replay",
            "kernel_source": if column.is_some() { "column" } else { "expected" },
            "kernel_provenance": column.as_ref().map(|c| c.provenance.as_json()),
            "nr_cpu_ids": nr_cpu_ids,
            "strict": args.strict,
            "cases": cases,
            "summary": {
                "agreement": agreement,
                "classification": counts,
                "surface_gaps": surface,
                "findings": findings.iter().collect::<Vec<_>>(),
                "per_file": per_file.iter().map(|(file, (n, bad))| serde_json::json!({
                    "file": file, "cases": n, "findings": bad,
                })).collect::<Vec<_>>(),
            },
        });
        let text = serde_json::to_string_pretty(&report).expect("serialize report");
        fs::write(path, text + "\n").expect("write report");
        println!("\nwrote {}", path.display());
    }

    if args.write_baseline {
        write_baseline(&args, &findings, &counts);
    }

    if args.gate {
        let baseline = args
            .baseline
            .as_ref()
            .map(|p| read_baseline(p))
            .unwrap_or_default();
        let new = new_findings(&findings, &baseline);
        if new.is_empty() {
            println!(
                "\ngate: no new findings ({} baseline findings)",
                baseline.len()
            );
        } else {
            eprintln!("\ngate: {} new finding(s):", new.len());
            for id in new.iter().take(40) {
                eprintln!("  {id}");
            }
            std::process::exit(1);
        }
    }
}

fn parse_args() -> Args {
    let argv: Vec<String> = env::args().skip(1).collect();
    let value = |flag: &str| -> Option<String> {
        argv.iter()
            .position(|a| a == flag)
            .and_then(|i| argv.get(i + 1))
            .cloned()
    };
    let has = |flag: &str| argv.iter().any(|a| a == flag);
    let manifest = value("--manifest").unwrap_or_else(|| usage());
    let programs = value("--programs").unwrap_or_else(|| usage());
    Args {
        manifest: PathBuf::from(manifest),
        programs: PathBuf::from(programs),
        kernel_column: value("--kernel-column").map(PathBuf::from),
        baseline: value("--baseline").map(PathBuf::from),
        json_out: value("--json").map(PathBuf::from),
        gate: has("--gate"),
        write_baseline: has("--write-baseline"),
        strict: has("--strict"),
        only_file: value("--only-file"),
        quiet: has("--quiet"),
        nr_cpu_ids: value("--nr-cpu-ids").and_then(|v| parse_nr_cpu_ids(&v)),
    }
}

fn usage() -> ! {
    eprintln!(
        "usage: replay --manifest <jsonl> --programs <dir>\n\
         \x20             [--kernel-column <jsonl>] [--baseline <json>] [--json <out>]\n\
         \x20             [--gate] [--write-baseline] [--strict] [--only-file <substr>]\n\
         \x20             [--nr-cpu-ids <n>] [--quiet]"
    );
    std::process::exit(2)
}

fn read_manifest(path: &Path) -> Vec<Row> {
    let text = fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("cannot read manifest {}: {e}", path.display());
        std::process::exit(2)
    });
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("manifest row"))
        .collect()
}

fn read_kernel_column(path: &Path) -> KernelColumn {
    let text = fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("cannot read kernel column {}: {e}", path.display());
        std::process::exit(2)
    });
    parse_kernel_column(path, &text).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2)
    })
}

fn parse_kernel_column(path: &Path, text: &str) -> Result<KernelColumn, String> {
    let mut rows = HashMap::new();
    let mut provenance: Option<KernelProvenance> = None;
    let mut nr_cpu_ids: Option<u32> = None;
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let lineno = index + 1;
        let row: KernelColumnRow = serde_json::from_str(line).map_err(|e| {
            format!(
                "{}:{lineno}: invalid kernel column row: {e}",
                path.display()
            )
        })?;
        if row.id.trim().is_empty() || has_control(&row.id) {
            return Err(format!(
                "{}:{lineno}: kernel column row needs a non-empty id",
                path.display()
            ));
        }
        if row.verdict != "ACCEPT" && row.verdict != "REJECT" {
            return Err(format!(
                "{}:{lineno}: invalid kernel verdict {:?} (expected ACCEPT or REJECT)",
                path.display(),
                row.verdict
            ));
        }
        if let Some(n) = row.nr_cpu_ids {
            if n == 0 {
                return Err(format!(
                    "{}:{lineno}: nr_cpu_ids must be >= 1",
                    path.display()
                ));
            }
            match nr_cpu_ids {
                None => nr_cpu_ids = Some(n),
                Some(existing) if existing != n => {
                    return Err(format!(
                        "{}:{lineno}: nr_cpu_ids mismatch ({n} != {existing})",
                        path.display()
                    ));
                }
                Some(_) => {}
            }
        }
        let row_prov = KernelProvenance {
            commit: row.kernel_commit.trim().to_string(),
            version: row.kernel_version.trim().to_string(),
            release: row.kernel_release.trim().to_string(),
        };
        if row_prov.commit.is_empty() || row_prov.version.is_empty() || row_prov.release.is_empty()
        {
            return Err(format!(
                "{}:{lineno}: kernel column row is missing kernel provenance",
                path.display()
            ));
        }
        if !valid_commit(&row_prov.commit) {
            return Err(format!(
                "{}:{lineno}: malformed kernel_commit {:?} (expected 7-40 hexadecimal characters)",
                path.display(),
                row_prov.commit
            ));
        }
        if has_control(&row_prov.version) || has_control(&row_prov.release) {
            return Err(format!(
                "{}:{lineno}: kernel provenance contains control characters",
                path.display()
            ));
        }
        match &provenance {
            None => provenance = Some(row_prov),
            Some(existing) if !provenance_matches(existing, &row_prov) => {
                return Err(format!(
                    "{}:{lineno}: kernel provenance mismatch (commit {:?}, release {:?}, version {:?})",
                    path.display(),
                    row_prov.commit,
                    row_prov.release,
                    row_prov.version
                ));
            }
            Some(_) => {}
        }
        if rows
            .insert(row.id.clone(), (row.verdict, row.message))
            .is_some()
        {
            return Err(format!(
                "{}:{lineno}: duplicate kernel column id {:?}",
                path.display(),
                row.id
            ));
        }
    }
    let provenance =
        provenance.ok_or_else(|| format!("{}: kernel column contains no rows", path.display()))?;
    Ok(KernelColumn {
        rows,
        provenance,
        nr_cpu_ids,
    })
}

fn valid_commit(commit: &str) -> bool {
    (7..=40).contains(&commit.len()) && commit.bytes().all(|b| b.is_ascii_hexdigit())
}

fn provenance_matches(a: &KernelProvenance, b: &KernelProvenance) -> bool {
    let commit_a = a.commit.to_ascii_lowercase();
    let commit_b = b.commit.to_ascii_lowercase();
    let commits_match = commit_a == commit_b
        || (commit_a.len() >= 7
            && commit_b.len() >= 7
            && (commit_a.starts_with(&commit_b) || commit_b.starts_with(&commit_a)));
    commits_match && a.version == b.version && a.release == b.release
}

fn has_control(value: &str) -> bool {
    value.chars().any(|c| c < ' ' || c == '\u{7f}')
}

fn read_baseline(path: &Path) -> BTreeSet<String> {
    let text = fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("cannot read baseline {}: {e}", path.display());
        std::process::exit(2)
    });
    let value: serde_json::Value = serde_json::from_str(&text).expect("baseline json");
    value
        .get("allowed_findings")
        .and_then(|v| v.as_array())
        .map(|rows| {
            rows.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn write_baseline(args: &Args, findings: &BTreeSet<String>, counts: &BTreeMap<&str, usize>) {
    let path = args
        .baseline
        .clone()
        .unwrap_or_else(|| PathBuf::from("tools/replay-baseline.json"));
    let body = serde_json::json!({
        "kernel_source": if args.kernel_column.is_some() { "column" } else { "expected" },
        "strict": args.strict,
        "counts": counts,
        "allowed_findings": findings.iter().collect::<Vec<_>>(),
    });
    let text = serde_json::to_string_pretty(&body).expect("serialize baseline");
    fs::write(&path, text + "\n").expect("write baseline");
    println!(
        "\nwrote baseline {} ({} findings)",
        path.display(),
        findings.len()
    );
}

/// The kernel selftest harness assigns map fds at load time; mirror it by
/// registering a map description for every referenced fd.
fn register_default_maps(env: &mut BpfVerifierEnv, bytes: &[u8], fixups: &[String]) {
    let info = map_info_for_fixups(fixups);
    for fd in referenced_map_fds(bytes) {
        env.register_map(fd, info);
    }
}

/// Register the corpus program's maps sidecar (#204) when one exists
/// (`<id>.bin.maps`, `<id>.maps`, or a sibling `maps.json`), otherwise
/// fall back to the selftest fixup defaults.
fn register_maps(env: &mut BpfVerifierEnv, path: &Path, bytes: &[u8], fixups: &[String]) {
    let sidecar = rand_verifier::env::parse_maps_sidecar(&path.to_string_lossy());
    if sidecar.is_empty() {
        register_default_maps(env, bytes, fixups);
    } else {
        for (fd, info) in sidecar {
            env.register_map(fd, info);
        }
    }
}

/// Map metadata for a selftest program, derived from its fixup names
/// (`tools/testing/selftests/bpf/test_verifier.c` creates each map with
/// fixed sizes). The manifest records the fixup *set* per program, not
/// the fd→fixup assignment; every pinned corpus program has at most one
/// map fixup, so a single description covers all referenced fds. A
/// program with several map fixups falls back to `array_default()`
/// rather than guessing which fd is which.
fn map_info_for_fixups(fixups: &[String]) -> MapInfo {
    let maps: Vec<&str> = fixups
        .iter()
        .map(String::as_str)
        .filter(|name| name.starts_with("fixup_map_"))
        .collect();
    if maps.len() != 1 {
        return MapInfo::array_default();
    }
    map_info_for_fixup(maps[0])
}

/// The map created for each `fixup_map_*` name in test_verifier.c. The
/// model only distinguishes ARRAY and RINGBUF map types, so the HASH /
/// PERF_EVENT_ARRAY / REUSEPORT_SOCKARRAY maps keep the ARRAY type but
/// carry their real key/value sizes (which the bounds checks use).
fn map_info_for_fixup(name: &str) -> MapInfo {
    let array = |key_size: u32, value_size: u32| MapInfo {
        map_type: MapType::Array,
        key_size,
        value_size,
        max_entries: 1,
    };
    match name {
        // create_map(BPF_MAP_TYPE_HASH, sizeof(long long), ...)
        "fixup_map_hash_8b" => array(8, 8),
        "fixup_map_hash_16b" => array(8, 16),
        "fixup_map_hash_48b" => array(8, 48),
        // create_map(BPF_MAP_TYPE_ARRAY, sizeof(int), ...)
        "fixup_map_array_48b" | "fixup_map_array_ro" | "fixup_map_array_wo" => array(4, 48),
        "fixup_map_array_small" => array(4, 1),
        "fixup_map_spin_lock" => array(4, 8),
        "fixup_map_timer" => array(4, 16),
        "fixup_map_kptr" => array(4, 24),
        // __create_map(BPF_MAP_TYPE_PERF_EVENT_ARRAY, sizeof(int), sizeof(int), ...)
        "fixup_map_event_output" => array(4, 4),
        "fixup_map_reuseport_array" => array(4, 8),
        // create_map(BPF_MAP_TYPE_RINGBUF, 0, 0, getpagesize())
        "fixup_map_ringbuf" => MapInfo {
            map_type: MapType::Ringbuf,
            key_size: 0,
            value_size: 0,
            max_entries: 4096,
        },
        _ => MapInfo::array_default(),
    }
}

fn verdict_of(verdict: &str, message: Option<&str>) -> SideVerdict {
    if verdict.eq_ignore_ascii_case("ACCEPT") {
        SideVerdict::Accept
    } else {
        SideVerdict::Reject {
            category: message
                .map(rand_verifier::klog::categorize_reason)
                .unwrap_or(ReasonCategory::Other),
        }
    }
}

fn side_name(side: &SideVerdict) -> &'static str {
    match side {
        SideVerdict::Accept => "ACCEPT",
        SideVerdict::Reject { .. } => "REJECT",
        SideVerdict::Skipped => "SKIPPED",
    }
}

/// The program type of a corpus row: a missing field means the loader's
/// default (`BPF_PROG_TYPE_SOCKET_FILTER`).
fn prog_type_of(row: &Row) -> ProgType {
    row.prog_type
        .as_deref()
        .and_then(ProgType::parse)
        .unwrap_or_default()
}

/// Prog types without a context model are a surface gap, not a model
/// disagreement (#131, #135).
fn unsupported_prog_type(prog_type: ProgType) -> Option<SurfaceGapKind> {
    if prog_type.ctx_model().is_none() {
        Some(SurfaceGapKind::UnmodeledProgType)
    } else {
        None
    }
}

fn print_summary(
    agreement: &BTreeMap<&str, usize>,
    counts: &BTreeMap<&str, usize>,
    per_file: &BTreeMap<String, (usize, usize)>,
    surface: &BTreeMap<String, usize>,
    quiet: bool,
) {
    if quiet {
        return;
    }
    println!("agreement             count");
    let mut raw_total = 0;
    for (key, value) in agreement {
        println!("{key:<22}{value:>6}");
        raw_total += value;
    }
    println!("{:<22}{raw_total:>6}", "total");

    println!("\nclassification        count");
    let mut total = 0;
    for (key, value) in counts {
        println!("{key:<22}{value:>6}");
        total += value;
    }
    println!("{:<22}{total:>6}", "total");

    if !surface.is_empty() {
        println!("\nsurface gap            count");
        for (key, value) in surface {
            println!("{key:<22}{value:>6}");
        }
    }

    println!("\nfile                                  n  findings");
    for (file, (n, bad)) in per_file {
        if *bad > 0 {
            println!("{file:<36}{n:>4}{bad:>10}");
        }
    }
}

/// Findings not covered by the committed baseline — the gate's failure set.
/// Shrinking the set (a model learns a surface) is allowed; growing it is not.
fn new_findings(findings: &BTreeSet<String>, baseline: &BTreeSet<String>) -> Vec<String> {
    findings.difference(baseline).cloned().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(items: &[&str]) -> BTreeSet<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn fixup_map_names_carry_real_map_metadata() {
        let array48 = map_info_for_fixups(&["fixup_map_array_48b".to_string()]);
        assert_eq!(array48.map_type, MapType::Array);
        assert_eq!((array48.key_size, array48.value_size), (4, 48));
        let hash48 = map_info_for_fixups(&["fixup_map_hash_48b".to_string()]);
        assert_eq!((hash48.key_size, hash48.value_size), (8, 48));
        let kptr = map_info_for_fixups(&["fixup_map_kptr".to_string()]);
        assert_eq!(kptr.value_size, 24);
        let ringbuf = map_info_for_fixups(&["fixup_map_ringbuf".to_string()]);
        assert_eq!(ringbuf.map_type, MapType::Ringbuf);

        // no map fixup, several map fixups, or an unknown name fall back
        assert_eq!(map_info_for_fixups(&[]), MapInfo::array_default());
        assert_eq!(
            map_info_for_fixups(&[
                "fixup_map_array_48b".to_string(),
                "fixup_map_kptr".to_string(),
            ]),
            MapInfo::array_default()
        );
        assert_eq!(
            map_info_for_fixups(&["fixup_map_unknown".to_string()]),
            MapInfo::array_default()
        );

        // non-map fixups do not prevent using the map fixup
        let timer = map_info_for_fixups(&["fixup_map_timer".to_string(), "kfunc_call".to_string()]);
        assert_eq!(timer.value_size, 16);
    }

    #[test]
    fn manifest_rows_parse_fixups() {
        let row: Row = serde_json::from_str(
            r#"{"id":"x","name":"n","file":"f.c","expected":"ACCEPT","fixups":["fixup_map_array_48b"]}"#,
        )
        .unwrap();
        assert_eq!(row.fixups, vec!["fixup_map_array_48b"]);
        let legacy: Row =
            serde_json::from_str(r#"{"id":"x","name":"n","file":"f.c","expected":"ACCEPT"}"#)
                .unwrap();
        assert!(legacy.fixups.is_empty());
    }

    #[test]
    fn registered_maps_use_the_fixup_metadata() {
        // ldimm64 map_fd 0 + exit: one referenced map fd
        let mut bytes = vec![0x18, 0x11, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        bytes.extend_from_slice(&[0x95, 0, 0, 0, 0, 0, 0, 0]);
        let mut env = BpfVerifierEnv::new();
        register_default_maps(&mut env, &bytes, &["fixup_map_array_48b".to_string()]);
        let maps = env.maps();
        assert_eq!(maps.len(), 1);
        assert_eq!(maps[&0].value_size, 48);
        assert_eq!(maps[&0].key_size, 4);

        let mut env = BpfVerifierEnv::new();
        register_default_maps(&mut env, &bytes, &[]);
        assert_eq!(env.maps()[&0], MapInfo::array_default());
    }

    #[test]
    fn gate_allows_shrinking_and_rejects_growth() {
        let findings = set(&["a", "b"]);
        assert!(new_findings(&findings, &set(&["a", "b", "c"])).is_empty());
        let new = new_findings(&findings, &set(&["a"]));
        assert_eq!(new.len(), 1);
        assert_eq!(new[0], "b");
    }

    #[test]
    fn kernel_verdict_mapping_uses_the_message_category() {
        assert!(matches!(verdict_of("ACCEPT", None), SideVerdict::Accept));
        assert!(matches!(
            verdict_of("REJECT", Some("invalid read from stack off -8")),
            SideVerdict::Reject {
                category: ReasonCategory::UninitRead
            }
        ));
        assert!(matches!(
            verdict_of("REJECT", None),
            SideVerdict::Reject {
                category: ReasonCategory::Other
            }
        ));
    }

    const COLUMN_COMMIT: &str = "a30c772627b2ef4bc715332b1b04938a914556cd";
    const COLUMN_VERSION: &str = "Linux version 7.2.0-rc6 (gcc 14.2.0) #1 SMP";
    const COLUMN_RELEASE: &str = "7.2.0-rc6";

    fn column_row(id: &str, verdict: &str) -> serde_json::Value {
        serde_json::json!({
            "id": id,
            "verdict": verdict,
            "message": null,
            "kernel_commit": COLUMN_COMMIT,
            "kernel_version": COLUMN_VERSION,
            "kernel_release": COLUMN_RELEASE,
        })
    }

    fn parse_column(rows: &[serde_json::Value]) -> Result<KernelColumn, String> {
        let text = rows
            .iter()
            .map(serde_json::Value::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        parse_kernel_column(Path::new("column.jsonl"), &text)
    }

    #[test]
    fn kernel_column_parses_provenance_and_ignores_extra_fields() {
        let mut row = column_row("basic__000", "ACCEPT");
        row["errno"] = serde_json::json!(13);
        row["insn_idx"] = serde_json::json!(3);
        let column = parse_column(&[row, column_row("basic__001", "REJECT")]).unwrap();
        assert_eq!(column.rows.len(), 2);
        assert_eq!(column.rows["basic__000"].0, "ACCEPT");
        assert_eq!(
            column.provenance.as_json(),
            serde_json::json!({
                "kernel_commit": COLUMN_COMMIT,
                "kernel_version": COLUMN_VERSION,
                "kernel_release": COLUMN_RELEASE,
            })
        );
    }

    #[test]
    fn kernel_column_rejects_missing_or_empty_provenance() {
        let mut missing = column_row("basic__000", "ACCEPT");
        missing.as_object_mut().unwrap().remove("kernel_commit");
        let err = parse_column(&[missing]).unwrap_err();
        assert!(err.contains("invalid kernel column row"), "{err}");

        let mut empty = column_row("basic__000", "ACCEPT");
        empty["kernel_version"] = serde_json::json!("  ");
        let err = parse_column(&[empty]).unwrap_err();
        assert!(err.contains("missing kernel provenance"), "{err}");
    }

    #[test]
    fn kernel_column_rejects_malformed_provenance_verdict_and_ids() {
        let mut bad_commit = column_row("basic__000", "ACCEPT");
        bad_commit["kernel_commit"] = serde_json::json!("not-a-sha");
        let err = parse_column(&[bad_commit]).unwrap_err();
        assert!(err.contains("malformed kernel_commit"), "{err}");

        let err = parse_column(&[column_row("basic__000", "MAYBE")]).unwrap_err();
        assert!(err.contains("invalid kernel verdict"), "{err}");

        let err = parse_column(&[
            column_row("basic__000", "ACCEPT"),
            column_row("basic__000", "REJECT"),
        ])
        .unwrap_err();
        assert!(err.contains("duplicate kernel column id"), "{err}");
    }

    #[test]
    fn kernel_column_rejects_inconsistent_or_empty_columns() {
        let err = parse_column(&[]).unwrap_err();
        assert!(err.contains("contains no rows"), "{err}");

        let mut other_kernel = column_row("basic__001", "REJECT");
        other_kernel["kernel_commit"] = serde_json::json!("deadbeef");
        other_kernel["kernel_version"] = serde_json::json!("Linux version 7.3.0-rc1");
        other_kernel["kernel_release"] = serde_json::json!("7.3.0-rc1");
        let err = parse_column(&[column_row("basic__000", "ACCEPT"), other_kernel]).unwrap_err();
        assert!(err.contains("kernel provenance mismatch"), "{err}");
    }

    #[test]
    fn kernel_column_accepts_optional_nr_cpu_ids_and_rejects_mismatch() {
        let mut with_cpus = column_row("basic__000", "ACCEPT");
        with_cpus["nr_cpu_ids"] = serde_json::json!(1);
        let column = parse_column(&[with_cpus]).unwrap();
        assert_eq!(column.nr_cpu_ids, Some(1));

        // rows without the optional field still parse
        let column = parse_column(&[column_row("basic__000", "ACCEPT")]).unwrap();
        assert_eq!(column.nr_cpu_ids, None);

        let mut two = column_row("basic__001", "REJECT");
        two["nr_cpu_ids"] = serde_json::json!(2);
        let mut one = column_row("basic__000", "ACCEPT");
        one["nr_cpu_ids"] = serde_json::json!(1);
        let err = parse_column(&[one, two]).unwrap_err();
        assert!(err.contains("nr_cpu_ids mismatch"), "{err}");
    }

    #[test]
    fn kernel_column_accepts_abbreviated_commit_prefix_across_rows() {
        let mut short = column_row("basic__001", "REJECT");
        short["kernel_commit"] = serde_json::json!("a30c772627b2");
        let column = parse_column(&[column_row("basic__000", "ACCEPT"), short]).unwrap();
        assert_eq!(column.rows.len(), 2);
    }
}
