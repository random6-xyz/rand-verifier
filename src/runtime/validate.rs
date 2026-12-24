// ── Runtime-vs-kernel differential validation (BPF_PROG_TEST_RUN) ─────────
//!
//! Compares one deterministic runtime-model execution with the observation
//! returned by a real kernel `BPF_PROG_TEST_RUN` (directly on the host or
//! transported through the guest agent as a `TESTRUN {json}` line). The
//! comparison covers the program return value (`r0`/`retval`) and
//! observable ARRAY map writes. A program the kernel did not accept (or a
//! test run that could not be performed) produces a *skipped* report —
//! `compared = false`, never `agree = true`, so validation gates can tell
//! agreement from missing evidence.

use std::collections::{BTreeMap, BTreeSet};

use super::{
    RuntimeConfig, RuntimeInput, RuntimeOutcome, RuntimeStatus, TraceSummary, run_runtime,
};
use crate::env::MapType;
use crate::insn::BpfInsn;
use crate::krun::{KernelOutcome, KernelTestRun};

/// Kernel-side observation consumed by [`compare_runtime_with_kernel`].
/// It is intentionally decoupled from the krun/QEMU transport types so
/// unit tests can construct synthetic observations.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KernelObservation {
    /// Short outcome name: `accept`, `reject`, `privilege`, `skipped`,
    /// `no-error-line`, `invalid-program`.
    pub outcome: String,
    pub accepted: bool,
    pub message: Option<String>,
    pub retval: Option<u32>,
    pub data_out: Option<Vec<u8>>,
    pub ctx_out: Option<Vec<u8>>,
    pub duration: Option<u32>,
    /// ARRAY map entries read back after the run, keyed by (fd, index).
    pub map_values: BTreeMap<(u32, u64), Vec<u8>>,
    /// False when the transport could not observe map values (QEMU
    /// TESTRUN line carries no maps, or a host lookup failed).
    pub map_values_available: bool,
    /// Failure of the test-run step itself (errno or malformed payload).
    pub test_run_error: Option<String>,
}

impl KernelObservation {
    /// Convert a direct host `load_and_test_run` result.
    pub fn from_kernel_test_run(result: &KernelTestRun) -> Self {
        let (outcome, accepted, message) = match &result.outcome {
            KernelOutcome::Accept => ("accept".to_string(), true, None),
            KernelOutcome::Reject {
                insn_idx,
                message,
                category,
            } => (
                "reject".to_string(),
                false,
                Some(format!("insn {insn_idx}: {message} ({category:?})")),
            ),
            KernelOutcome::Privilege => (
                "privilege".to_string(),
                false,
                Some("EPERM (privilege)".to_string()),
            ),
            KernelOutcome::NoErrorLine { errno } => (
                "no-error-line".to_string(),
                false,
                Some(format!("errno {errno} (no verifier log line)")),
            ),
            KernelOutcome::InvalidProgram => (
                "invalid-program".to_string(),
                false,
                Some("invalid program".to_string()),
            ),
        };
        Self {
            outcome,
            accepted,
            message,
            retval: result.retval,
            data_out: result.data_out.clone(),
            ctx_out: result.ctx_out.clone(),
            duration: result.duration,
            map_values: result.map_values.clone(),
            map_values_available: result.map_lookup_error.is_none(),
            test_run_error: result.test_run_errno.map(|e| format!("errno={e}")),
        }
    }
}

/// One compared ARRAY map entry (`runtime_hex`/`kernel_hex` in reports).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MapWriteComparison {
    pub fd: u32,
    pub index: u64,
    pub runtime: Vec<u8>,
    pub kernel: Vec<u8>,
    pub agree: bool,
}

/// One disagreement between the runtime model and the kernel execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationMismatch {
    /// Stable mismatch class (`retval`, `map-write`, `runtime-violation`).
    pub kind: String,
    pub detail: String,
}

/// Result of one validation comparison. `compared == false` with a
/// `skipped_reason` means no differential evidence was obtained (the
/// kernel rejected the program, the test run failed, the host lacks
/// BPF permission, or the runtime model cannot cover the program).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationReport {
    pub name: String,
    /// Kernel column kind (`host` or `qemu`).
    pub kernel: String,
    pub kernel_outcome: String,
    pub kernel_message: Option<String>,
    pub compared: bool,
    pub agree: bool,
    pub skipped_reason: Option<String>,
    pub retval_kernel: Option<u32>,
    pub retval_runtime: Option<u64>,
    pub map_writes: Vec<MapWriteComparison>,
    pub mismatches: Vec<ValidationMismatch>,
    pub runtime_status: String,
    pub data_out: Option<Vec<u8>>,
    pub ctx_out: Option<Vec<u8>>,
    pub duration: Option<u32>,
}

/// Build the deterministic [`RuntimeInput`] matching a test-run input.
pub fn runtime_input_for(data: &[u8], ctx: &[u8]) -> RuntimeInput {
    RuntimeInput {
        ctx: ctx.to_vec(),
        packet: data.to_vec(),
        map_values: BTreeMap::new(),
        helper_scalars: Vec::new(),
        decisions: Vec::new(),
        keyed_channels: BTreeMap::new(),
    }
}

/// Run one deterministic runtime execution with the same data/context
/// bytes passed to `BPF_PROG_TEST_RUN`.
pub fn execute_runtime(
    prog: &[BpfInsn],
    cfg: &RuntimeConfig,
    data: &[u8],
    ctx: &[u8],
) -> RuntimeOutcome {
    run_runtime(prog, cfg, &runtime_input_for(data, ctx))
}

/// Name of a runtime status for reports.
pub fn runtime_status_name(status: &RuntimeStatus) -> &'static str {
    match status {
        RuntimeStatus::Clean => "clean",
        RuntimeStatus::Violation(_) => "violation",
        RuntimeStatus::Unsupported { .. } => "unsupported",
        RuntimeStatus::BudgetExceeded => "budget-exceeded",
    }
}

/// A skipped validation (no differential evidence). Infrastructure or
/// non-ACCEPT outcomes must go through this, never through `agree`.
pub fn skipped_report(
    name: &str,
    kernel: &str,
    observation: &KernelObservation,
    reason: impl Into<String>,
) -> ValidationReport {
    ValidationReport {
        name: name.to_string(),
        kernel: kernel.to_string(),
        kernel_outcome: observation.outcome.clone(),
        kernel_message: observation.message.clone(),
        compared: false,
        agree: false,
        skipped_reason: Some(reason.into()),
        retval_kernel: observation.retval,
        retval_runtime: None,
        map_writes: Vec::new(),
        mismatches: Vec::new(),
        runtime_status: "not-run".to_string(),
        data_out: observation.data_out.clone(),
        ctx_out: observation.ctx_out.clone(),
        duration: observation.duration,
    }
}

fn is_array_map(cfg: &RuntimeConfig, fd: u32) -> bool {
    cfg.maps
        .get(&fd)
        .map(|info| info.map_type == MapType::Array)
        .unwrap_or(true)
}

fn is_zero(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| b == 0)
}

fn compare_map_writes(
    trace: &TraceSummary,
    observation: &KernelObservation,
    cfg: &RuntimeConfig,
) -> (Vec<MapWriteComparison>, Vec<ValidationMismatch>) {
    let mut keys: BTreeSet<(u32, u64)> = BTreeSet::new();
    for key in trace.map_writes.keys() {
        if is_array_map(cfg, key.0) {
            keys.insert(*key);
        }
    }
    // Include kernel-side non-zero entries the runtime did not model,
    // but ignore untouched kernel zero defaults unless runtime wrote the
    // key (the map report would otherwise list every allocated entry).
    for (key, value) in &observation.map_values {
        if is_array_map(cfg, key.0) && (trace.map_writes.contains_key(key) || !is_zero(value)) {
            keys.insert(*key);
        }
    }

    let mut comparisons = Vec::new();
    let mut mismatches = Vec::new();
    for key in keys {
        let runtime_value = match trace.map_writes.get(&key) {
            Some(bytes) => bytes.clone(),
            None => {
                // The kernel entry exists (or cfg knows the map): the
                // runtime's untouched value is the zero default.
                let len = observation
                    .map_values
                    .get(&key)
                    .map(Vec::len)
                    .or_else(|| cfg.maps.get(&key.0).map(|m| m.value_size as usize))
                    .unwrap_or(0);
                vec![0u8; len]
            }
        };
        let kernel_value = match observation.map_values.get(&key) {
            Some(bytes) => bytes.clone(),
            None => {
                // Runtime wrote an entry the kernel report does not carry:
                // compare against the kernel's zero default of the same
                // value width.
                vec![0u8; runtime_value.len()]
            }
        };
        let agree = runtime_value == kernel_value;
        if !agree {
            mismatches.push(ValidationMismatch {
                kind: "map-write".to_string(),
                detail: format!(
                    "fd={} index={} runtime_hex={} kernel_hex={}",
                    key.0,
                    key.1,
                    hex_encode(&runtime_value),
                    hex_encode(&kernel_value)
                ),
            });
        }
        comparisons.push(MapWriteComparison {
            fd: key.0,
            index: key.1,
            runtime: runtime_value,
            kernel: kernel_value,
            agree,
        });
    }
    (comparisons, mismatches)
}

/// Compare one deterministic runtime execution with a kernel observation.
///
/// Retval comparison uses the kernel ABI width (the kernel `retval` is a
/// `u32`; runtime `r0` is the full 64-bit register, compared on its low
/// 32 bits). ARRAY map writes are compared only when kernel map values
/// are available; otherwise map comparison is skipped while the retval
/// comparison still runs.
pub fn compare_runtime_with_kernel(
    name: &str,
    kernel: &str,
    observation: &KernelObservation,
    runtime: &RuntimeOutcome,
    cfg: &RuntimeConfig,
) -> ValidationReport {
    let mut report = ValidationReport {
        name: name.to_string(),
        kernel: kernel.to_string(),
        kernel_outcome: observation.outcome.clone(),
        kernel_message: observation.message.clone(),
        compared: false,
        agree: false,
        skipped_reason: None,
        retval_kernel: observation.retval,
        retval_runtime: runtime.trace.retval,
        map_writes: Vec::new(),
        mismatches: Vec::new(),
        runtime_status: runtime_status_name(&runtime.status).to_string(),
        data_out: observation.data_out.clone(),
        ctx_out: observation.ctx_out.clone(),
        duration: observation.duration,
    };

    if !observation.accepted {
        let reason = match observation.message.as_deref() {
            Some(msg) => format!("kernel-{}: {msg}", observation.outcome),
            None => format!("kernel-{}", observation.outcome),
        };
        report.skipped_reason = Some(reason);
        return report;
    }
    if let Some(err) = &observation.test_run_error {
        report.skipped_reason = Some(format!("kernel-test-run-error: {err}"));
        return report;
    }
    let Some(kernel_retval) = observation.retval else {
        report.skipped_reason = Some("kernel-test-run-missing-retval".to_string());
        return report;
    };
    match &runtime.status {
        RuntimeStatus::Unsupported { pc, reason } => {
            report.skipped_reason = Some(format!("runtime-unsupported pc={pc}: {reason}"));
            return report;
        }
        RuntimeStatus::BudgetExceeded => {
            report.skipped_reason = Some("runtime-budget-exceeded".to_string());
            return report;
        }
        RuntimeStatus::Clean | RuntimeStatus::Violation(_) => {}
    }

    report.compared = true;
    match &runtime.status {
        RuntimeStatus::Violation(v) => {
            report.mismatches.push(ValidationMismatch {
                kind: "runtime-violation".to_string(),
                detail: format!(
                    "pc={} class={} invariant={} detail={}",
                    v.pc,
                    v.class.code(),
                    v.invariant.name(),
                    v.detail
                ),
            });
        }
        _ => match runtime.trace.retval {
            Some(runtime_retval) => {
                if (runtime_retval as u32) as u64 != kernel_retval as u64 {
                    report.mismatches.push(ValidationMismatch {
                        kind: "retval".to_string(),
                        detail: format!(
                            "kernel={kernel_retval} runtime={runtime_retval} (low32={})",
                            runtime_retval as u32
                        ),
                    });
                }
            }
            None => {
                report.mismatches.push(ValidationMismatch {
                    kind: "retval".to_string(),
                    detail: format!("kernel={kernel_retval} runtime=<missing>"),
                });
            }
        },
    }

    if observation.map_values_available && matches!(runtime.status, RuntimeStatus::Clean) {
        let (comparisons, mismatches) = compare_map_writes(&runtime.trace, observation, cfg);
        report.map_writes = comparisons;
        report.mismatches.extend(mismatches);
    }
    report.agree = report.compared && report.mismatches.is_empty();
    report
}

/// Parse the JSON payload of an agent `TESTRUN {json}` line.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TestRunObservation {
    pub retval: Option<u32>,
    pub data_out: Option<Vec<u8>>,
    pub ctx_out: Option<Vec<u8>>,
    pub duration: Option<u32>,
}

/// Parse the `TESTRUN {json}` payload object (`retval`,
/// `data_out_hex`, `ctx_out_hex`, `duration`; null for absent values).
pub fn parse_testrun_json(value: &serde_json::Value) -> Result<TestRunObservation, String> {
    let obj = value
        .as_object()
        .ok_or_else(|| "TESTRUN payload is not a JSON object".to_string())?;
    let retval = match obj.get("retval") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| "TESTRUN retval must be a non-negative integer".to_string())?;
            Some(u32::try_from(n).map_err(|_| "TESTRUN retval does not fit in u32".to_string())?)
        }
    };
    let duration = match obj.get("duration") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| "TESTRUN duration must be a non-negative integer".to_string())?;
            Some(u32::try_from(n).map_err(|_| "TESTRUN duration does not fit in u32".to_string())?)
        }
    };
    Ok(TestRunObservation {
        retval,
        data_out: parse_opt_hex(obj.get("data_out_hex"), "data_out_hex")?,
        ctx_out: parse_opt_hex(obj.get("ctx_out_hex"), "ctx_out_hex")?,
        duration,
    })
}

fn parse_opt_hex(
    value: Option<&serde_json::Value>,
    field: &str,
) -> Result<Option<Vec<u8>>, String> {
    match value {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(s)) => hex_decode(s)
            .map(Some)
            .map_err(|e| format!("TESTRUN {field}: {e}")),
        Some(_) => Err(format!("TESTRUN {field} must be a hex string or null")),
    }
}

/// Lowercase hex encoding (the protocol/report encoding).
pub fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{:02x}", b));
    }
    out
}

/// Decode a hex string (either case; surrounding whitespace ignored).
pub fn hex_decode(text: &str) -> Result<Vec<u8>, String> {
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

fn json_str(value: &str) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "\"\"".to_string())
}

fn json_opt_str(value: Option<&str>) -> String {
    match value {
        Some(s) => json_str(s),
        None => "null".to_string(),
    }
}

fn json_opt_num(value: Option<u64>) -> String {
    match value {
        Some(v) => v.to_string(),
        None => "null".to_string(),
    }
}

fn json_opt_hex(value: Option<&[u8]>) -> String {
    match value {
        Some(bytes) => format!("\"{}\"", hex_encode(bytes)),
        None => "null".to_string(),
    }
}

/// Render a [`ValidationReport`] as deterministic single-line JSON. The
/// required gate keys are `compared`, `agree`, `mismatches`, `kernel`,
/// `retval_kernel`, `retval_runtime`, `map_writes`, `runtime_status` and
/// `kernel_message`.
pub fn report_to_json(report: &ValidationReport) -> String {
    let map_writes: Vec<String> = report
        .map_writes
        .iter()
        .map(|entry| {
            format!(
                "{{\"fd\":{},\"index\":{},\"agree\":{},\"runtime_hex\":\"{}\",\"kernel_hex\":\"{}\"}}",
                entry.fd,
                entry.index,
                entry.agree,
                hex_encode(&entry.runtime),
                hex_encode(&entry.kernel)
            )
        })
        .collect();
    let mismatches: Vec<String> = report
        .mismatches
        .iter()
        .map(|m| {
            format!(
                "{{\"kind\":{},\"detail\":{}}}",
                json_str(&m.kind),
                json_str(&m.detail)
            )
        })
        .collect();
    format!(
        "{{\"name\":{},\"kernel\":{},\"kernel_outcome\":{},\"kernel_message\":{},\"compared\":{},\"agree\":{},\"skipped_reason\":{},\"retval_kernel\":{},\"retval_runtime\":{},\"map_writes\":[{}],\"mismatches\":[{}],\"runtime_status\":{},\"data_out_hex\":{},\"ctx_out_hex\":{},\"duration\":{}}}",
        json_str(&report.name),
        json_str(&report.kernel),
        json_str(&report.kernel_outcome),
        json_opt_str(report.kernel_message.as_deref()),
        report.compared,
        report.agree,
        json_opt_str(report.skipped_reason.as_deref()),
        json_opt_num(report.retval_kernel.map(|v| v as u64)),
        json_opt_num(report.retval_runtime),
        map_writes.join(","),
        mismatches.join(","),
        json_str(&report.runtime_status),
        json_opt_hex(report.data_out.as_deref()),
        json_opt_hex(report.ctx_out.as_deref()),
        json_opt_num(report.duration.map(|v| v as u64))
    )
}

/// Human-readable report (stdout unless `--quiet`/`--json`).
pub fn report_to_text(report: &ValidationReport) -> String {
    let mut out = String::new();
    out.push_str(&format!("program: {}\n", report.name));
    match report.kernel_message.as_deref() {
        Some(msg) => out.push_str(&format!(
            "kernel: {} ({}) - {}\n",
            report.kernel, report.kernel_outcome, msg
        )),
        None => out.push_str(&format!(
            "kernel: {} ({})\n",
            report.kernel, report.kernel_outcome
        )),
    }
    out.push_str(&format!("runtime_status: {}\n", report.runtime_status));
    if report.compared {
        out.push_str(&format!(
            "retval: kernel={} runtime={}\n",
            report
                .retval_kernel
                .map(|v| v.to_string())
                .unwrap_or_else(|| "-".into()),
            report
                .retval_runtime
                .map(|v| v.to_string())
                .unwrap_or_else(|| "-".into())
        ));
        let map_mismatches = report.map_writes.iter().filter(|m| !m.agree).count();
        out.push_str(&format!(
            "maps: {} compared, {} mismatch(es)\n",
            report.map_writes.len(),
            map_mismatches
        ));
        out.push_str(&format!("mismatches: {}\n", report.mismatches.len()));
        for mismatch in &report.mismatches {
            out.push_str(&format!("  - {}: {}\n", mismatch.kind, mismatch.detail));
        }
    } else {
        out.push_str(&format!(
            "skipped: {}\n",
            report.skipped_reason.as_deref().unwrap_or("no evidence")
        ));
    }
    let result = if !report.compared {
        "skipped"
    } else if report.agree {
        "agree"
    } else {
        "mismatch"
    };
    out.push_str(&format!("result: {result}\n"));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::MapInfo;
    use crate::runtime::{GapClass, Origin, Violation};
    use std::collections::HashMap;

    fn test_cfg() -> RuntimeConfig {
        let mut maps = HashMap::new();
        maps.insert(
            1,
            MapInfo {
                map_type: MapType::Array,
                key_size: 4,
                value_size: 8,
                max_entries: 1,
            },
        );
        RuntimeConfig {
            maps,
            ..RuntimeConfig::default()
        }
    }

    fn clean_outcome(retval: u64, map_writes: BTreeMap<(u32, u64), Vec<u8>>) -> RuntimeOutcome {
        RuntimeOutcome {
            status: RuntimeStatus::Clean,
            trace: TraceSummary {
                retval: Some(retval),
                map_writes,
                ..TraceSummary::default()
            },
        }
    }

    fn accepted_observation(retval: u32) -> KernelObservation {
        KernelObservation {
            outcome: "accept".to_string(),
            accepted: true,
            retval: Some(retval),
            map_values: BTreeMap::new(),
            map_values_available: true,
            ..KernelObservation::default()
        }
    }

    #[test]
    fn agree_on_retval_and_map_write() {
        let cfg = test_cfg();
        let mut runtime_maps = BTreeMap::new();
        runtime_maps.insert((1, 0), vec![1, 2, 3, 4, 0, 0, 0, 0]);
        let runtime = clean_outcome(42, runtime_maps.clone());
        let mut obs = accepted_observation(42);
        obs.map_values = runtime_maps;
        let report = compare_runtime_with_kernel("prog", "host", &obs, &runtime, &cfg);
        assert!(report.compared);
        assert!(report.agree, "{report:?}");
        assert!(report.mismatches.is_empty());
        assert_eq!(report.map_writes.len(), 1);
        assert!(report.map_writes[0].agree);
    }

    #[test]
    fn mismatch_retval_and_map_write_are_reported() {
        let cfg = test_cfg();
        let mut runtime_maps = BTreeMap::new();
        runtime_maps.insert((1, 0), vec![9, 0, 0, 0, 0, 0, 0, 0]);
        let runtime = clean_outcome(7, runtime_maps);
        let mut obs = accepted_observation(8);
        obs.map_values.insert((1, 0), vec![0; 8]);
        let report = compare_runtime_with_kernel("prog", "host", &obs, &runtime, &cfg);
        assert!(report.compared);
        assert!(!report.agree);
        let kinds: Vec<&str> = report.mismatches.iter().map(|m| m.kind.as_str()).collect();
        assert!(kinds.contains(&"retval"), "{kinds:?}");
        assert!(kinds.contains(&"map-write"), "{kinds:?}");
        assert_eq!(report.map_writes.len(), 1);
        assert!(!report.map_writes[0].agree);
        assert!(report.mismatches.iter().any(|m| m.kind == "map-write"
            && m.detail.contains("fd=1 index=0")
            && m.detail.contains("runtime_hex=0900000000000000")
            && m.detail.contains("kernel_hex=0000000000000000")));
    }

    #[test]
    fn kernel_zero_default_is_comparable_when_runtime_wrote() {
        let cfg = test_cfg();
        let mut runtime_maps = BTreeMap::new();
        runtime_maps.insert((1, 0), vec![5, 0, 0, 0, 0, 0, 0, 0]);
        let runtime = clean_outcome(0, runtime_maps);
        // Kernel map lookup succeeded but carries no entry for (1, 0):
        // compare against its zero default (and flag the write).
        let obs = accepted_observation(0);
        let report = compare_runtime_with_kernel("prog", "host", &obs, &runtime, &cfg);
        assert!(report.compared);
        assert!(!report.agree);
        assert_eq!(report.map_writes.len(), 1);
        assert_eq!(report.map_writes[0].kernel, vec![0u8; 8]);
        assert_eq!(report.mismatches[0].kind, "map-write");
    }

    #[test]
    fn kernel_only_nonzero_map_write_is_a_mismatch() {
        let cfg = test_cfg();
        let runtime = clean_outcome(0, BTreeMap::new());
        let mut obs = accepted_observation(0);
        obs.map_values.insert((1, 0), vec![1, 0, 0, 0, 0, 0, 0, 0]);
        let report = compare_runtime_with_kernel("prog", "host", &obs, &runtime, &cfg);
        assert!(!report.agree);
        assert_eq!(report.map_writes.len(), 1);
        assert_eq!(report.map_writes[0].runtime, vec![0u8; 8]);
        assert_eq!(report.mismatches[0].kind, "map-write");
    }

    #[test]
    fn unavailable_map_values_skip_map_compare_but_keep_retval_compare() {
        let cfg = test_cfg();
        let mut runtime_maps = BTreeMap::new();
        runtime_maps.insert((1, 0), vec![5, 0, 0, 0, 0, 0, 0, 0]);
        let runtime = clean_outcome(0, runtime_maps);
        let mut obs = accepted_observation(0);
        obs.map_values_available = false;
        let report = compare_runtime_with_kernel("prog", "qemu", &obs, &runtime, &cfg);
        assert!(report.compared);
        assert!(report.agree);
        assert!(report.map_writes.is_empty());
    }

    #[test]
    fn low32_retval_compare_matches_kernel_abi() {
        let cfg = test_cfg();
        let runtime = clean_outcome(0x1_0000_0000, BTreeMap::new());
        let obs = accepted_observation(0);
        let report = compare_runtime_with_kernel("prog", "host", &obs, &runtime, &cfg);
        assert!(report.agree, "{report:?}");
        assert_eq!(report.retval_runtime, Some(0x1_0000_0000));
    }

    #[test]
    fn rejected_or_privileged_kernel_is_skipped_not_agreeing() {
        let cfg = test_cfg();
        let runtime = clean_outcome(0, BTreeMap::new());
        for (outcome, message) in [
            ("reject", Some("invalid mem access".to_string())),
            ("privilege", Some("EPERM (privilege)".to_string())),
            ("skipped", Some("qemu: parse/read failure".to_string())),
        ] {
            let obs = KernelObservation {
                outcome: outcome.to_string(),
                accepted: false,
                message,
                ..KernelObservation::default()
            };
            let report = compare_runtime_with_kernel("prog", "host", &obs, &runtime, &cfg);
            assert!(!report.compared);
            assert!(!report.agree);
            assert!(report.skipped_reason.is_some());
            assert!(report.mismatches.is_empty());
        }
    }

    #[test]
    fn test_run_errors_and_runtime_surface_gaps_are_skipped() {
        let cfg = test_cfg();
        let runtime = clean_outcome(0, BTreeMap::new());
        let mut obs = accepted_observation(0);
        obs.test_run_error = Some("errno=22".to_string());
        let report = compare_runtime_with_kernel("prog", "host", &obs, &runtime, &cfg);
        assert!(!report.compared && !report.agree);
        assert!(report.skipped_reason.unwrap().contains("errno=22"));

        let unsupported = RuntimeOutcome {
            status: RuntimeStatus::Unsupported {
                pc: 1,
                reason: "helper 99".to_string(),
            },
            trace: TraceSummary::default(),
        };
        let report = compare_runtime_with_kernel(
            "prog",
            "host",
            &accepted_observation(0),
            &unsupported,
            &cfg,
        );
        assert!(!report.compared && !report.agree);
        assert!(
            report
                .skipped_reason
                .unwrap()
                .contains("runtime-unsupported")
        );

        let budget = RuntimeOutcome {
            status: RuntimeStatus::BudgetExceeded,
            trace: TraceSummary::default(),
        };
        let report =
            compare_runtime_with_kernel("prog", "host", &accepted_observation(0), &budget, &cfg);
        assert!(!report.compared && !report.agree);
        assert_eq!(
            report.skipped_reason.as_deref(),
            Some("runtime-budget-exceeded")
        );
    }

    #[test]
    fn runtime_violation_is_a_mismatch_not_a_skip() {
        let cfg = test_cfg();
        let violation = Violation::new(2, "stx".to_string(), GapClass::G1, "stack", 0, 8, "oob")
            .with_origin(Origin::Const);
        let runtime = RuntimeOutcome {
            status: RuntimeStatus::Violation(violation),
            trace: TraceSummary::default(),
        };
        let report =
            compare_runtime_with_kernel("prog", "host", &accepted_observation(0), &runtime, &cfg);
        assert!(report.compared);
        assert!(!report.agree);
        assert_eq!(report.mismatches.len(), 1);
        assert_eq!(report.mismatches[0].kind, "runtime-violation");
        assert_eq!(report.runtime_status, "violation");
    }

    #[test]
    fn skipped_report_is_explicit_and_never_agrees() {
        let obs = KernelObservation {
            outcome: "privilege".to_string(),
            accepted: false,
            message: Some("EPERM".to_string()),
            ..KernelObservation::default()
        };
        let report = skipped_report("prog", "host", &obs, "kernel-privilege");
        assert!(!report.compared);
        assert!(!report.agree);
        assert_eq!(report.skipped_reason.as_deref(), Some("kernel-privilege"));
    }

    #[test]
    fn kernel_test_run_observation_maps_transport_fields() {
        let mut map_values = BTreeMap::new();
        map_values.insert((1, 0), vec![7; 8]);
        let result = KernelTestRun {
            outcome: KernelOutcome::Accept,
            log: String::new(),
            retval: Some(3),
            data_out: Some(vec![1, 2]),
            ctx_out: Some(vec![3]),
            duration: Some(9),
            map_values,
            test_run_errno: None,
            map_lookup_error: None,
        };
        let obs = KernelObservation::from_kernel_test_run(&result);
        assert_eq!(obs.outcome, "accept");
        assert!(obs.accepted);
        assert_eq!(obs.retval, Some(3));
        assert_eq!(obs.data_out, Some(vec![1, 2]));
        assert_eq!(obs.ctx_out, Some(vec![3]));
        assert_eq!(obs.duration, Some(9));
        assert!(obs.map_values_available);

        let mut lookup_failed = result.clone();
        lookup_failed.map_lookup_error = Some(2);
        lookup_failed.test_run_errno = Some(22);
        let obs = KernelObservation::from_kernel_test_run(&lookup_failed);
        assert!(!obs.map_values_available);
        assert_eq!(obs.test_run_error.as_deref(), Some("errno=22"));
    }

    #[test]
    fn testrun_json_parses_fields_and_nulls_and_rejects_malformed() {
        let value = serde_json::json!({
            "retval": 12,
            "data_out_hex": "0a0b",
            "ctx_out_hex": null,
            "duration": 5
        });
        let parsed = parse_testrun_json(&value).unwrap();
        assert_eq!(parsed.retval, Some(12));
        assert_eq!(parsed.data_out, Some(vec![10, 11]));
        assert_eq!(parsed.ctx_out, None);
        assert_eq!(parsed.duration, Some(5));

        let nulls = serde_json::json!({
            "retval": null,
            "data_out_hex": null,
            "ctx_out_hex": null,
            "duration": null
        });
        let parsed = parse_testrun_json(&nulls).unwrap();
        assert_eq!(parsed, TestRunObservation::default());

        for bad in [
            serde_json::json!([]),
            serde_json::json!({"retval": -1}),
            serde_json::json!({"retval": 4294967296u64}),
            serde_json::json!({"duration": "x"}),
            serde_json::json!({"data_out_hex": 5}),
            serde_json::json!({"ctx_out_hex": "zz"}),
            serde_json::json!({"ctx_out_hex": "0"}),
        ] {
            assert!(
                parse_testrun_json(&bad).is_err(),
                "expected error for {bad}"
            );
        }
    }

    #[test]
    fn hex_roundtrip_and_deterministic_report_json() {
        assert_eq!(hex_encode(&[0x00, 0xab, 0xff]), "00abff");
        assert_eq!(hex_decode("00ABff").unwrap(), vec![0x00, 0xab, 0xff]);
        assert_eq!(hex_decode("").unwrap(), Vec::<u8>::new());
        assert!(hex_decode("0").is_err());
        assert!(hex_decode("zz").is_err());

        let cfg = test_cfg();
        let mut runtime_maps = BTreeMap::new();
        runtime_maps.insert((1, 0), vec![0xaa; 8]);
        let runtime = clean_outcome(1, runtime_maps);
        let mut obs = accepted_observation(2);
        obs.map_values.insert((1, 0), vec![0xbb; 8]);
        obs.message = Some("note \"quoted\"".to_string());
        let report = compare_runtime_with_kernel("prog", "host", &obs, &runtime, &cfg);
        let json = report_to_json(&report);
        for key in [
            "\"compared\":true",
            "\"agree\":false",
            "\"mismatches\":[",
            "\"kernel\":\"host\"",
            "\"retval_kernel\":2",
            "\"retval_runtime\":1",
            "\"map_writes\":[",
            "\"runtime_status\":\"clean\"",
            "\"kernel_message\":\"note \\\"quoted\\\"\"",
        ] {
            assert!(json.contains(key), "missing {key} in {json}");
        }
        assert_eq!(json, report_to_json(&report));
    }

    #[test]
    fn dynptr_errno_retvals_compare_on_the_kernel_abi_width() {
        // dynptr_from_mem with flags != 0 fails with -EINVAL and leaves an
        // empty dynptr; the following dynptr_read also returns -EINVAL, so
        // the kernel observation for the same input carries retval -22.
        let cfg = test_cfg();
        let prog = vec![
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm { dst: 1, imm: -32 },
            BpfInsn::MovImm { dst: 2, imm: 8 },
            BpfInsn::MovImm { dst: 3, imm: 1 },
            BpfInsn::MovReg { dst: 4, src: 10 },
            BpfInsn::AddImm { dst: 4, imm: -16 },
            BpfInsn::Call { imm: 197 },
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm { dst: 1, imm: -48 },
            BpfInsn::MovImm { dst: 2, imm: 8 },
            BpfInsn::MovReg { dst: 3, src: 10 },
            BpfInsn::AddImm { dst: 3, imm: -16 },
            BpfInsn::MovImm { dst: 4, imm: 0 },
            BpfInsn::MovImm { dst: 5, imm: 0 },
            BpfInsn::Call { imm: 201 },
            BpfInsn::Exit,
        ];
        let runtime = execute_runtime(&prog, &cfg, &[], &[0u8; 192]);
        assert!(
            matches!(runtime.status, RuntimeStatus::Clean),
            "{:?}",
            runtime.status
        );
        assert_eq!(runtime.trace.retval, Some((-22i64) as u64));

        // the kernel returning the same errno agrees (compared on low 32)
        let obs = accepted_observation((-22i32) as u32);
        let report = compare_runtime_with_kernel("prog", "host", &obs, &runtime, &cfg);
        assert!(report.compared && report.agree, "{report:?}");

        // a successful kernel run disagrees with the failing model
        let obs = accepted_observation(0);
        let report = compare_runtime_with_kernel("prog", "host", &obs, &runtime, &cfg);
        assert!(report.compared && !report.agree, "{report:?}");
        assert_eq!(report.mismatches[0].kind, "retval");
    }

    #[test]
    fn execute_runtime_runs_deterministically() {
        // r0 = 42; exit
        let prog = vec![BpfInsn::MovImm { dst: 0, imm: 42 }, BpfInsn::Exit];
        let cfg = RuntimeConfig::default();
        let out = execute_runtime(&prog, &cfg, &[0u8; 64], &[0u8; 192]);
        assert!(matches!(out.status, RuntimeStatus::Clean));
        assert_eq!(out.trace.retval, Some(42));
    }
}
