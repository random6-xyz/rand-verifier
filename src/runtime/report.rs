// ── Runtime GAP report rendering ────────────────────────────────────────────

use super::claim::{ClaimCheckResult, ClaimViolation};
use super::input::SearchResult;
use super::{
    Confirmation, GapVerdict, InputKey, KernelVerdict, RegObservation, RuntimeInput, RuntimeStatus,
    TraceSummary, Violation,
};
use crate::fuzz::novelty::normalize_message;
use crate::klog::{ClaimPoint, ClaimRange, ClaimTnum, ClaimValue};

/// Escape a string for JSON output.
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn hex_bytes(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{:02x}", b));
    }
    s
}

/// Serialize one input to JSON (deterministic field order). The keyed
/// helper/decision channels (per `(pc, ordinal)` — the channels the input
/// search actually writes, P1-1) are appended only when non-empty, so
/// pre-P2-2 artifacts stay byte-identical; `parse_input_json` is the
/// inverse and the deterministic-replay path (`gap_find --replay-input`).
pub fn input_to_json(input: &RuntimeInput) -> String {
    let maps: Vec<String> = input
        .map_values
        .iter()
        .map(|((fd, index), bytes)| {
            format!(
                "{{\"fd\":{fd},\"index\":{index},\"hex\":\"{}\"}}",
                hex_bytes(bytes)
            )
        })
        .collect();
    let keyed: Vec<String> = input
        .keyed_channels
        .iter()
        .map(|(key, value)| match key {
            InputKey::HelperScalar { pc, ordinal } => format!(
                "{{\"kind\":\"helper-scalar\",\"pc\":{pc},\"ordinal\":{ordinal},\"value\":{value}}}"
            ),
            InputKey::Decision { pc, ordinal } => format!(
                "{{\"kind\":\"decision\",\"pc\":{pc},\"ordinal\":{ordinal},\"value\":{value}}}"
            ),
        })
        .collect();
    let keyed_suffix = if keyed.is_empty() {
        String::new()
    } else {
        format!(",\"keyed_channels\":[{}]", keyed.join(","))
    };
    let mut out = format!(
        "{{\"ctx_hex\":\"{}\",\"packet_hex\":\"{}\",\"map_values\":[{}],\"helper_scalars\":[{}],\"decisions\":[{}]",
        hex_bytes(&input.ctx),
        hex_bytes(&input.packet),
        maps.join(","),
        input
            .helper_scalars
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(","),
        input
            .decisions
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(",")
    );
    out.push_str(&keyed_suffix);
    out.push('}');
    out
}

fn trace_to_json(trace: &TraceSummary) -> String {
    let pcs: Vec<String> = trace.pcs.iter().map(|p| p.to_string()).collect();
    let ctx: Vec<String> = trace
        .ctx_reads
        .iter()
        .map(|(o, w)| format!("{{\"off\":{o},\"width\":{w}}}"))
        .collect();
    let map: Vec<String> = trace
        .map_accesses
        .iter()
        .map(|(fd, idx, off, w)| {
            format!("{{\"fd\":{fd},\"index\":{idx},\"off\":{off},\"width\":{w}}}")
        })
        .collect();
    let packet: Vec<String> = trace
        .packet_accesses
        .iter()
        .map(|(o, w)| format!("{{\"off\":{o},\"width\":{w}}}"))
        .collect();
    let calls: Vec<String> = trace
        .helper_calls
        .iter()
        .map(|(pc, id)| format!("{{\"pc\":{pc},\"id\":{id}}}"))
        .collect();
    let mut reg_values: Vec<String> = Vec::new();
    for ((pc, reg), observations) in &trace.register_values {
        for obs in observations {
            let obs_json = match obs {
                RegObservation::Scalar(v) => {
                    format!("{{\"kind\":\"scalar\",\"value\":{v}}}")
                }
                RegObservation::Ptr { kind, offset } => format!(
                    "{{\"kind\":\"pointer\",\"type\":\"{}\",\"offset\":{offset}}}",
                    json_escape(kind)
                ),
                RegObservation::Poison => "{\"kind\":\"poison\"}".to_string(),
            };
            reg_values.push(format!(
                "{{\"pc\":{pc},\"reg\":{reg},\"value\":{obs_json}}}"
            ));
        }
    }
    let reg_suffix = if reg_values.is_empty() {
        String::new()
    } else {
        format!(",\"register_values\":[{}]", reg_values.join(","))
    };
    format!(
        "{{\"steps\":{},\"exit_pc\":{},\"retval\":{},\"pcs\":[{}],\"ctx_reads\":[{}],\"map_accesses\":[{}],\"packet_accesses\":[{}],\"helper_calls\":[{}]{}}}",
        trace.steps,
        trace
            .exit_pc
            .map(|p| p.to_string())
            .unwrap_or_else(|| "null".into()),
        trace
            .retval
            .map(|r| r.to_string())
            .unwrap_or_else(|| "null".into()),
        pcs.join(","),
        ctx.join(","),
        map.join(","),
        packet.join(","),
        calls.join(","),
        reg_suffix
    )
}

fn opt_i64_json(v: Option<i64>) -> String {
    v.map(|x| x.to_string()).unwrap_or_else(|| "null".into())
}

fn opt_u64_json(v: Option<u64>) -> String {
    v.map(|x| x.to_string()).unwrap_or_else(|| "null".into())
}

fn opt_i32_json(v: Option<i32>) -> String {
    v.map(|x| x.to_string()).unwrap_or_else(|| "null".into())
}

fn opt_u32_json(v: Option<u32>) -> String {
    v.map(|x| x.to_string()).unwrap_or_else(|| "null".into())
}

fn tnum_json(v: Option<ClaimTnum>) -> String {
    match v {
        Some(t) => format!("{{\"value\":{},\"mask\":{}}}", t.value, t.mask),
        None => "null".to_string(),
    }
}

fn range_fields_json(r: &ClaimRange) -> String {
    format!(
        "\"smin\":{},\"smax\":{},\"umin\":{},\"umax\":{},\"smin32\":{},\"smax32\":{},\"umin32\":{},\"umax32\":{},\"tnum\":{}",
        opt_i64_json(r.smin),
        opt_i64_json(r.smax),
        opt_u64_json(r.umin),
        opt_u64_json(r.umax),
        opt_i32_json(r.smin32),
        opt_i32_json(r.smax32),
        opt_u32_json(r.umin32),
        opt_u32_json(r.umax32),
        tnum_json(r.tnum),
    )
}

fn claim_value_json(v: &ClaimValue) -> String {
    match v {
        ClaimValue::Constant(x) => format!("{{\"kind\":\"constant\",\"value\":{x}}}"),
        ClaimValue::Scalar(r) => format!("{{\"kind\":\"scalar\",{}}}", range_fields_json(r)),
        ClaimValue::Pointer {
            kind,
            offset,
            imm,
            extra,
        } => {
            let offset_json = match offset {
                Some(r) => format!("{{{}}}", range_fields_json(r)),
                None => "null".to_string(),
            };
            format!(
                "{{\"kind\":\"pointer\",\"type\":\"{}\",\"offset\":{},\"imm\":{},\"extra\":\"{}\"}}",
                json_escape(kind),
                offset_json,
                opt_i64_json(*imm),
                json_escape(extra),
            )
        }
        ClaimValue::Unparsed(raw) => {
            format!("{{\"kind\":\"unparsed\",\"raw\":\"{}\"}}", json_escape(raw))
        }
    }
}

fn observation_json(o: &RegObservation) -> String {
    match o {
        RegObservation::Scalar(v) => {
            format!("{{\"kind\":\"scalar\",\"value\":{v},\"hex\":\"0x{v:x}\"}}")
        }
        RegObservation::Ptr { kind, offset } => format!(
            "{{\"kind\":\"pointer\",\"type\":\"{}\",\"offset\":{offset}}}",
            json_escape(kind)
        ),
        RegObservation::Poison => "{\"kind\":\"poison\"}".to_string(),
    }
}

fn claim_point_name(point: ClaimPoint) -> &'static str {
    match point {
        ClaimPoint::Pre => "pre",
        ClaimPoint::From => "from",
        ClaimPoint::Post => "post",
    }
}

fn claim_violation_json(v: &ClaimViolation) -> String {
    format!(
        "{{\"kind\":\"claim-mismatch\",\"subkind\":\"{}\",\"class\":\"{}\",\"class_name\":\"{}\",\"invariant\":\"{}\",\"root_cause\":\"{}\",\"pc\":{},\"reg\":{},\"frame\":{},\"claimed\":{},\"actual\":{},\"detail\":\"{}\",\"source\":\"{}\",\"source_line\":{},\"speculative\":{}}}",
        v.kind.name(),
        v.class.code(),
        v.class.name(),
        v.class.invariant().name(),
        v.root_cause().name(),
        v.pc,
        v.reg,
        v.frame,
        claim_value_json(&v.claimed),
        observation_json(&v.actual),
        json_escape(&v.detail),
        claim_point_name(v.source),
        v.source_line,
        v.speculative,
    )
}

fn range_fields_text(r: &ClaimRange) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(v) = r.smin {
        parts.push(format!("smin={v}"));
    }
    if let Some(v) = r.smax {
        parts.push(format!("smax={v}"));
    }
    if let Some(v) = r.umin {
        parts.push(format!("umin={v}"));
    }
    if let Some(v) = r.umax {
        parts.push(format!("umax={v}"));
    }
    if let Some(v) = r.smin32 {
        parts.push(format!("smin32={v}"));
    }
    if let Some(v) = r.smax32 {
        parts.push(format!("smax32={v}"));
    }
    if let Some(v) = r.umin32 {
        parts.push(format!("umin32={v}"));
    }
    if let Some(v) = r.umax32 {
        parts.push(format!("umax32={v}"));
    }
    if let Some(t) = r.tnum {
        parts.push(format!("var_off=(0x{:x}; 0x{:x})", t.value, t.mask));
    }
    parts.join(",")
}

fn claim_value_text(v: &ClaimValue) -> String {
    match v {
        ClaimValue::Constant(x) => format!("constant(0x{x:x})"),
        ClaimValue::Scalar(r) => format!("scalar({})", range_fields_text(r)),
        ClaimValue::Pointer {
            kind,
            offset,
            imm,
            extra,
        } => {
            let mut parts = vec![format!("type={kind}")];
            if let Some(i) = imm {
                parts.push(format!("imm={i}"));
            }
            if let Some(r) = offset {
                parts.push(format!("offset({})", range_fields_text(r)));
            }
            if !extra.is_empty() {
                parts.push(format!("extra={extra}"));
            }
            format!("pointer({})", parts.join(","))
        }
        ClaimValue::Unparsed(raw) => format!("unparsed({raw})"),
    }
}

fn observation_text(o: &RegObservation) -> String {
    match o {
        RegObservation::Scalar(v) => format!("scalar({v}/0x{v:x})"),
        RegObservation::Ptr { kind, offset } => {
            format!("pointer(type={kind},offset={offset})")
        }
        RegObservation::Poison => "poison".to_string(),
    }
}

/// The P2-2 triage fields appended to a report: the finding status
/// (`crate::fuzz::oracle::FindingStatus::name()`) and the finding
/// signature ([`runtime_finding_signature`] /
/// [`claim_finding_signature`]). `replay` marks a deterministic-replay
/// rerun (`gap_find --replay-input`). Strings are passed pre-rendered so
/// this module stays independent of the oracle taxonomy.
#[derive(Debug, Clone, Copy, Default)]
pub struct Triage<'a> {
    pub status: Option<&'a str>,
    pub signature: Option<&'a str>,
    pub replay: bool,
}

impl<'a> Triage<'a> {
    /// No triage fields (pre-P2-2 report shape).
    pub fn none() -> Self {
        Self::default()
    }
}

/// The P2-2 finding signature of a runtime violation:
/// `(class, pc/insn pattern, claimed-vs-actual, verifier reason)`. Immediates
/// in the insn and the kernel reason collapse to `#`
/// ([`crate::fuzz::novelty::normalize_message`]) so variants of one rule
/// violation share a signature, while pc/class/insvariant/root-cause keep
/// distinct causes apart.
pub fn runtime_finding_signature(v: &Violation, kernel_reason: Option<&str>) -> String {
    format!(
        "{}|pc={}|insn={}|claimed={}|actual={}:{}|verifier={}",
        v.class.code(),
        v.pc,
        normalize_message(&v.insn),
        v.invariant.name(),
        v.root_cause.name(),
        v.region,
        kernel_reason
            .map(normalize_message)
            .unwrap_or_else(|| "accept".to_string()),
    )
}

/// The P2-2 finding signature of a verifier-claim mismatch (the
/// claimed-vs-actual axis is the claim oracle's own payload).
pub fn claim_finding_signature(v: &ClaimViolation, kernel_reason: Option<&str>) -> String {
    format!(
        "claim-mismatch|pc={}|r{}|claimed={}|actual={}|verifier={}",
        v.pc,
        v.reg,
        normalize_message(&claim_value_text(&v.claimed)),
        normalize_message(&observation_text(&v.actual)),
        kernel_reason
            .map(normalize_message)
            .unwrap_or_else(|| "accept".to_string()),
    )
}

/// Parse a stored `input.json` back into a [`RuntimeInput`] — the inverse
/// of [`input_to_json`] and the deterministic-replay input path
/// (`gap_find --replay-input`). Unknown fields are ignored (forward
/// compatibility); a missing field defaults to the all-zero lane.
pub fn parse_input_json(text: &str) -> Result<RuntimeInput, String> {
    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|e| format!("invalid input JSON: {e}"))?;
    let obj = value
        .as_object()
        .ok_or_else(|| "input JSON must be an object".to_string())?;
    let hex_field = |name: &str| -> Result<Vec<u8>, String> {
        let raw = obj.get(name).and_then(|v| v.as_str()).unwrap_or("");
        hex_decode(raw).map_err(|e| format!("field {name}: {e}"))
    };
    let ctx = hex_field("ctx_hex")?;
    let packet = hex_field("packet_hex")?;
    let mut map_values = std::collections::BTreeMap::new();
    if let Some(entries) = obj.get("map_values").and_then(|v| v.as_array()) {
        for entry in entries {
            let get = |name: &str| entry.get(name).cloned().unwrap_or(serde_json::Value::Null);
            let fd = get("fd").as_u64().unwrap_or(0) as u32;
            let index = get("index").as_u64().unwrap_or(0);
            let hex = get("hex").as_str().unwrap_or("").to_string();
            let bytes = hex_decode(&hex).map_err(|e| format!("map_values entry: {e}"))?;
            map_values.insert((fd, index), bytes);
        }
    }
    let scalars = obj
        .get("helper_scalars")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|v| v.as_u64()).collect::<Vec<u64>>())
        .unwrap_or_default();
    let decisions = obj
        .get("decisions")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|v| v.as_u64()).collect::<Vec<u64>>())
        .unwrap_or_default();
    let mut keyed_channels = std::collections::BTreeMap::new();
    if let Some(entries) = obj.get("keyed_channels").and_then(|v| v.as_array()) {
        for entry in entries {
            let get = |name: &str| entry.get(name).cloned().unwrap_or(serde_json::Value::Null);
            let kind = get("kind").as_str().unwrap_or("").to_string();
            let pc = get("pc").as_u64().unwrap_or(0) as u32;
            let ordinal = get("ordinal").as_u64().unwrap_or(0) as u32;
            let value = get("value").as_u64().unwrap_or(0);
            let key = match kind.as_str() {
                "helper-scalar" => InputKey::HelperScalar { pc, ordinal },
                "decision" => InputKey::Decision { pc, ordinal },
                other => return Err(format!("keyed_channels: unknown kind {other:?}")),
            };
            keyed_channels.insert(key, value);
        }
    }
    Ok(RuntimeInput {
        ctx,
        packet,
        map_values,
        helper_scalars: scalars,
        decisions,
        keyed_channels,
    })
}

fn hex_decode(s: &str) -> Result<Vec<u8>, String> {
    let s = s.trim();
    if !s.len().is_multiple_of(2) {
        return Err("odd-length hex string".to_string());
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let bytes = s.as_bytes();
    for pair in bytes.chunks(2) {
        let hi = (pair[0] as char)
            .to_digit(16)
            .ok_or_else(|| format!("invalid hex byte {:?}", pair[0] as char))?;
        let lo = (pair[1] as char)
            .to_digit(16)
            .ok_or_else(|| format!("invalid hex byte {:?}", pair[1] as char))?;
        out.push((hi * 16 + lo) as u8);
    }
    Ok(out)
}

/// Append one already-rendered top-level JSON field before the closing
/// brace.
fn push_json_field(out: &mut String, field: &str) {
    out.pop(); // trailing '}'
    out.push(',');
    out.push_str(field);
    out.push('}');
}

/// Render the full machine-readable GAP report as JSON.
pub fn render_json(
    name: &str,
    verdict: GapVerdict,
    confirmation: Confirmation,
    kernel: KernelVerdict,
    kernel_message: Option<&str>,
    result: &SearchResult,
) -> String {
    render_json_with_claim(
        name,
        verdict,
        confirmation,
        kernel,
        kernel_message,
        result,
        None,
        Triage::none(),
    )
}

/// Render the full JSON report, optionally attaching a claim-oracle
/// violation and the P2-2 triage fields (status, signature, replay). The
/// output is byte-identical to [`render_json`] when `claim` is `None` and
/// `triage` is [`Triage::none`].
#[allow(clippy::too_many_arguments)]
pub fn render_json_with_claim(
    name: &str,
    verdict: GapVerdict,
    confirmation: Confirmation,
    kernel: KernelVerdict,
    kernel_message: Option<&str>,
    result: &SearchResult,
    claim: Option<&ClaimCheckResult>,
    triage: Triage<'_>,
) -> String {
    let kernel_name = match kernel {
        KernelVerdict::Accept => "accept",
        KernelVerdict::Reject => "reject",
        KernelVerdict::Skipped => "skipped",
    };
    let violation = match &result.outcome.status {
        RuntimeStatus::Violation(v) => format!(
            "{{\"pc\":{},\"class\":\"{}\",\"class_name\":\"{}\",\"invariant\":\"{}\",\"region\":\"{}\",\"offset\":{},\"width\":{},\"detail\":\"{}\",\"insn\":\"{}\",\"origin\":\"{}\",\"root_cause\":\"{}\"}}",
            v.pc,
            v.class.code(),
            v.class.name(),
            v.invariant.name(),
            json_escape(&v.region),
            v.offset,
            v.width,
            json_escape(&v.detail),
            json_escape(&v.insn),
            v.origin.name(),
            v.root_cause.name()
        ),
        RuntimeStatus::Unsupported { pc, reason } => format!(
            "{{\"unsupported\":true,\"pc\":{pc},\"reason\":\"{}\"}}",
            json_escape(reason)
        ),
        RuntimeStatus::BudgetExceeded => "{\"budget_exceeded\":true}".to_string(),
        RuntimeStatus::Clean => "null".to_string(),
    };
    let violating_input = result
        .violating_input
        .as_ref()
        .map(input_to_json)
        .unwrap_or_else(|| "null".to_string());
    let mut out = format!(
        "{{\"name\":\"{}\",\"verdict\":\"{}\",\"is_finding\":{},\"confirmation\":\"{}\",\"kernel\":\"{}\",\"kernel_message\":{},\"inputs_tried\":{},\"edges_seen\":{},\"pcs_seen\":{},\"violation\":{},\"input\":{},\"trace\":{}}}",
        json_escape(name),
        verdict.name(),
        verdict.is_finding(),
        confirmation.name(),
        kernel_name,
        kernel_message
            .map(|m| format!("\"{}\"", json_escape(m)))
            .unwrap_or_else(|| "null".to_string()),
        result.inputs_tried,
        result.edges_seen,
        result.pcs_seen,
        violation,
        violating_input,
        trace_to_json(&result.outcome.trace)
    );
    if let Some(violation) = claim.and_then(ClaimCheckResult::first_violation) {
        push_json_field(
            &mut out,
            &format!("\"claim_violation\":{}", claim_violation_json(violation)),
        );
    }
    if let Some(status) = triage.status {
        push_json_field(&mut out, &format!("\"status\":\"{}\"", json_escape(status)));
    }
    if let Some(signature) = triage.signature {
        push_json_field(
            &mut out,
            &format!("\"signature\":\"{}\"", json_escape(signature)),
        );
    }
    if triage.replay {
        push_json_field(&mut out, "\"replay\":true");
    }
    out
}

/// Render a concise human-readable summary.
pub fn render_text(
    name: &str,
    verdict: GapVerdict,
    confirmation: Confirmation,
    kernel: KernelVerdict,
    kernel_message: Option<&str>,
    result: &SearchResult,
) -> String {
    render_text_with_claim(
        name,
        verdict,
        confirmation,
        kernel,
        kernel_message,
        result,
        None,
        Triage::none(),
    )
}

/// Render the text report, optionally appending a claim-oracle violation
/// and the P2-2 triage fields (status, signature, replay).
#[allow(clippy::too_many_arguments)]
pub fn render_text_with_claim(
    name: &str,
    verdict: GapVerdict,
    confirmation: Confirmation,
    kernel: KernelVerdict,
    kernel_message: Option<&str>,
    result: &SearchResult,
    claim: Option<&ClaimCheckResult>,
    triage: Triage<'_>,
) -> String {
    let mut out = String::new();
    out.push_str(&format!("program: {name}\n"));
    out.push_str(&format!(
        "verdict: {} (finding={})\n",
        verdict.name(),
        verdict.is_finding()
    ));
    out.push_str(&format!("confirmation: {}\n", confirmation.name()));
    let kernel_name = match kernel {
        KernelVerdict::Accept => "accept",
        KernelVerdict::Reject => "reject",
        KernelVerdict::Skipped => "skipped",
    };
    out.push_str(&format!("kernel: {kernel_name}"));
    if let Some(msg) = kernel_message {
        out.push_str(&format!(" ({msg})"));
    }
    out.push('\n');
    out.push_str(&format!(
        "search: {} inputs, {} edges, {} pcs\n",
        result.inputs_tried, result.edges_seen, result.pcs_seen
    ));
    match &result.outcome.status {
        RuntimeStatus::Violation(v) => {
            out.push_str(&format!(
                "violation: {} {} [{}] pc={} region={} offset={} width={}\n",
                v.class.code(),
                v.class.name(),
                v.invariant.name(),
                v.pc,
                v.region,
                v.offset,
                v.width
            ));
            out.push_str(&format!("  detail: {}\n", v.detail));
            out.push_str(&format!("  insn: {}\n", v.insn));
            out.push_str(&format!(
                "  origin: {} root_cause: {}\n",
                v.origin.name(),
                v.root_cause.name()
            ));
            if let Some(input) = &result.violating_input {
                out.push_str(&format!("  input: {}\n", input_to_json(input)));
            }
        }
        RuntimeStatus::Unsupported { pc, reason } => {
            out.push_str(&format!("unsupported: pc={pc} reason={reason}\n"));
        }
        RuntimeStatus::BudgetExceeded => {
            out.push_str("inconclusive: runtime step budget exceeded\n");
        }
        RuntimeStatus::Clean => {
            out.push_str("no runtime violation found within the search budget\n");
        }
    }
    if let Some(v) = claim.and_then(ClaimCheckResult::first_violation) {
        out.push_str(&format!(
            "claim-mismatch: class={} subkind={} pc={} r{} frame={} claimed={} actual={} source={} line={} speculative={} detail={}\n",
            v.class.code(),
            v.kind.name(),
            v.pc,
            v.reg,
            v.frame,
            claim_value_text(&v.claimed),
            observation_text(&v.actual),
            claim_point_name(v.source),
            v.source_line,
            v.speculative,
            v.detail,
        ));
    }
    if let Some(status) = triage.status {
        out.push_str(&format!("status: {status}\n"));
    }
    if let Some(signature) = triage.signature {
        out.push_str(&format!("signature: {signature}\n"));
    }
    if triage.replay {
        out.push_str("replay: deterministic rerun from a stored input\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::klog::ClaimPoint;
    use crate::runtime::claim::{ClaimCheckResult, ClaimMismatchKind, ClaimViolation};
    use crate::runtime::{GapClass, RuntimeOutcome, RuntimeStatus, TraceSummary};
    use std::collections::BTreeMap;

    fn clean_result() -> SearchResult {
        SearchResult {
            outcome: RuntimeOutcome {
                status: RuntimeStatus::Clean,
                trace: TraceSummary::default(),
            },
            inputs_tried: 1,
            violating_input: None,
            edges_seen: 0,
            pcs_seen: 0,
        }
    }

    #[test]
    fn claim_json_fields_and_none_shape() {
        let result = clean_result();
        let base = render_json(
            "prog",
            GapVerdict::NoGapFound,
            Confirmation::ModelOnly,
            KernelVerdict::Accept,
            None,
            &result,
        );
        assert!(!base.contains("claim_violation"));
        let text_base = render_text(
            "prog",
            GapVerdict::NoGapFound,
            Confirmation::ModelOnly,
            KernelVerdict::Accept,
            None,
            &result,
        );
        assert!(!text_base.contains("claim-mismatch"));

        let empty = ClaimCheckResult::default();
        assert_eq!(
            render_json_with_claim(
                "prog",
                GapVerdict::NoGapFound,
                Confirmation::ModelOnly,
                KernelVerdict::Accept,
                None,
                &result,
                Some(&empty),
                Triage::none(),
            ),
            base
        );
        assert_eq!(
            render_text_with_claim(
                "prog",
                GapVerdict::NoGapFound,
                Confirmation::ModelOnly,
                KernelVerdict::Accept,
                None,
                &result,
                Some(&empty),
                Triage::none(),
            ),
            text_base
        );

        let claim = ClaimCheckResult {
            checked_pc_regs: 1,
            violations: vec![ClaimViolation {
                pc: 3,
                reg: 2,
                frame: 0,
                kind: ClaimMismatchKind::SignedRange,
                claimed: ClaimValue::Scalar(ClaimRange {
                    smin: Some(0),
                    smax: Some(5),
                    ..Default::default()
                }),
                actual: RegObservation::Scalar(10),
                source: ClaimPoint::From,
                speculative: false,
                source_line: 7,
                detail: "range \"quote\"".into(),
                class: GapClass::G7,
            }],
            skipped_pcs: 0,
            skipped_regs: 0,
        };
        let json = render_json_with_claim(
            "prog",
            GapVerdict::NoGapFound,
            Confirmation::ModelOnly,
            KernelVerdict::Accept,
            None,
            &result,
            Some(&claim),
            Triage::none(),
        );
        assert!(json.contains("\"claim_violation\""));
        assert!(json.contains("\"kind\":\"claim-mismatch\""));
        assert!(json.contains("\"subkind\":\"signed-range\""));
        assert!(json.contains("\"class\":\"G7\""));
        assert!(json.contains("\"pc\":3"));
        assert!(json.contains("\"reg\":2"));
        assert!(json.contains("\"root_cause\":\"range-precision\""));
        assert!(json.contains("range \\\"quote\\\""));
        let text = render_text_with_claim(
            "prog",
            GapVerdict::NoGapFound,
            Confirmation::ModelOnly,
            KernelVerdict::Accept,
            None,
            &result,
            Some(&claim),
            Triage::none(),
        );
        assert!(text.contains("claim-mismatch"));
        assert!(text.contains("pc=3"));
        assert!(text.contains("r2"));
        assert!(text.contains("claimed="));
        assert!(text.contains("actual=scalar(10/0xa)"));
    }

    #[test]
    fn trace_json_register_values_only_when_non_empty() {
        let mut trace = TraceSummary::default();
        let empty = trace_to_json(&trace);
        assert!(!empty.contains("register_values"));
        trace.register_values.insert(
            (2, 1),
            [RegObservation::Ptr {
                kind: "fp".into(),
                offset: -8,
            }]
            .into_iter()
            .collect(),
        );
        trace
            .register_values
            .insert((2, 2), [RegObservation::Poison].into_iter().collect());
        let json = trace_to_json(&trace);
        assert!(json.contains("\"register_values\""));
        assert!(json.contains("\"type\":\"fp\""));
        assert!(json.contains("\"offset\":-8"));
        assert!(json.contains("\"kind\":\"poison\""));
        let _ = BTreeMap::<u8, u8>::new();
    }

    /// The input JSON round-trips through `parse_input_json` — the
    /// deterministic-replay contract. The keyed channels (what the input
    /// search actually writes) must survive; the legacy shape without
    /// them must stay byte-identical (P2-2).
    #[test]
    fn input_json_round_trip() {
        let mut input = RuntimeInput::baseline(&crate::runtime::RuntimeConfig::default());
        input.ctx = vec![1, 2, 3, 4];
        input.packet = vec![0xaa, 0xbb];
        input.helper_scalars = vec![7, u64::MAX];
        input.decisions = vec![1];
        input.map_values.insert((2, 0), vec![9, 8]);
        input
            .keyed_channels
            .insert(InputKey::HelperScalar { pc: 4, ordinal: 0 }, 42);
        input
            .keyed_channels
            .insert(InputKey::Decision { pc: 9, ordinal: 2 }, 1);
        let json = input_to_json(&input);
        assert!(json.contains("\"keyed_channels\""));
        assert!(json.contains("\"kind\":\"helper-scalar\""));
        assert!(json.contains("\"kind\":\"decision\""));
        let parsed = parse_input_json(&json).unwrap();
        assert_eq!(parsed, input);
        // re-serializing the parsed input is byte-stable
        assert_eq!(input_to_json(&parsed), json);

        // legacy artifacts (no keyed channels) keep the old shape
        let mut legacy = input.clone();
        legacy.keyed_channels.clear();
        let legacy_json = input_to_json(&legacy);
        assert!(!legacy_json.contains("keyed_channels"));
        assert_eq!(parse_input_json(&legacy_json).unwrap(), legacy);

        // parse errors are explicit, not silent
        assert!(parse_input_json("{}").is_ok()); // all lanes default
        assert!(parse_input_json("[]").is_err());
        assert!(parse_input_json("{\"ctx_hex\":\"abc\"}").is_err()); // odd hex
        assert!(parse_input_json("{\"ctx_hex\":\"zz\"}").is_err()); // bad hex
        assert!(
            parse_input_json(
                "{\"keyed_channels\":[{\"kind\":\"bogus\",\"pc\":0,\"ordinal\":0,\"value\":0}]}"
            )
            .is_err()
        );
    }

    /// The P2-2 finding signature: same class/pc/rule share a signature
    /// while the varying immediates collapse to `#`.
    #[test]
    fn finding_signatures_normalize_literals() {
        let v = crate::runtime::Violation::new(
            7,
            "r1 += -520".to_string(),
            GapClass::G1,
            "stack",
            -520,
            8,
            "store outside the stack frame",
        );
        let sig = runtime_finding_signature(&v, Some("insn 7: invalid stack off=-520 size=8"));
        assert_eq!(
            sig,
            "G1|pc=7|insn=r1 += #|claimed=I1-memory-bounds|actual=unknown:stack|verifier=insn # invalid stack off=# size=#"
        );
        // a different offset, same rule → same signature
        let v2 = crate::runtime::Violation::new(
            7,
            "r1 += -1024".to_string(),
            GapClass::G1,
            "stack",
            -1024,
            8,
            "store outside the stack frame",
        );
        assert_eq!(
            runtime_finding_signature(&v2, Some("insn 7: invalid stack off=-1024 size=8")),
            sig
        );
        // a kernel-accepted finding has no reject reason
        assert!(runtime_finding_signature(&v, None).ends_with("verifier=accept"));
        // different pc stays a distinct signature
        let v3 = crate::runtime::Violation::new(
            8,
            "r1 += -520".to_string(),
            GapClass::G1,
            "stack",
            -520,
            8,
            "store outside the stack frame",
        );
        assert_ne!(
            runtime_finding_signature(&v3, None),
            runtime_finding_signature(&v, None)
        );

        let claim = ClaimViolation {
            pc: 3,
            reg: 2,
            frame: 0,
            kind: ClaimMismatchKind::SignedRange,
            claimed: ClaimValue::Scalar(ClaimRange {
                smin: Some(0),
                smax: Some(5),
                ..Default::default()
            }),
            actual: RegObservation::Scalar(10),
            source: ClaimPoint::From,
            speculative: false,
            source_line: 7,
            detail: String::new(),
            class: GapClass::G7,
        };
        let csig = claim_finding_signature(&claim, None);
        assert_eq!(
            csig,
            "claim-mismatch|pc=3|r2|claimed=scalar(smin=#,smax=#)|actual=scalar(#/#)|verifier=accept"
        );
    }

    /// The triage fields render into both report shapes; `Triage::none()`
    /// keeps the pre-P2-2 output byte-identical.
    #[test]
    fn triage_fields_render_in_both_shapes() {
        let result = clean_result();
        let base = render_json(
            "prog",
            GapVerdict::NoGapFound,
            Confirmation::ModelOnly,
            KernelVerdict::Accept,
            None,
            &result,
        );
        assert_eq!(
            render_json_with_claim(
                "prog",
                GapVerdict::NoGapFound,
                Confirmation::ModelOnly,
                KernelVerdict::Accept,
                None,
                &result,
                None,
                Triage::none(),
            ),
            base
        );
        let triage = Triage {
            status: Some("kernel-accept+runtime-violation"),
            signature: Some("G1|pc=7"),
            replay: true,
        };
        let json = render_json_with_claim(
            "prog",
            GapVerdict::NoGapFound,
            Confirmation::ModelOnly,
            KernelVerdict::Accept,
            None,
            &result,
            None,
            triage,
        );
        assert!(json.contains("\"status\":\"kernel-accept+runtime-violation\""));
        assert!(json.contains("\"signature\":\"G1|pc=7\""));
        assert!(json.contains("\"replay\":true"));
        let text = render_text_with_claim(
            "prog",
            GapVerdict::NoGapFound,
            Confirmation::ModelOnly,
            KernelVerdict::Accept,
            None,
            &result,
            None,
            triage,
        );
        assert!(text.contains("status: kernel-accept+runtime-violation"));
        assert!(text.contains("signature: G1|pc=7"));
        assert!(text.contains("replay: deterministic rerun from a stored input"));
    }
}
