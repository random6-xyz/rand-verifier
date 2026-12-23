// ── Runtime GAP report rendering ────────────────────────────────────────────

use super::input::SearchResult;
use super::{Confirmation, GapVerdict, KernelVerdict, RuntimeInput, RuntimeStatus, TraceSummary};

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

/// Serialize one input to JSON (deterministic field order).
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
    format!(
        "{{\"ctx_hex\":\"{}\",\"packet_hex\":\"{}\",\"map_values\":[{}],\"helper_scalars\":[{}],\"decisions\":[{}]}}",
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
    )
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
    format!(
        "{{\"steps\":{},\"exit_pc\":{},\"retval\":{},\"pcs\":[{}],\"ctx_reads\":[{}],\"map_accesses\":[{}],\"packet_accesses\":[{}],\"helper_calls\":[{}]}}",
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
        calls.join(",")
    )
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
    format!(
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
    )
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
    out
}
