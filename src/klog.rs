// ── Kernel verifier log parsing (issue #59) ─────────────────────────────────

/// The normalized reason category of a kernel verifier rejection.
///
/// The categories mirror the rand-verifier failure kinds so the diff
/// harness (#60) can compare the reasons of the two verifiers on the
/// same program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ReasonCategory {
    /// Reading a register or stack slot before it was initialized
    /// ("R%d !read_ok", "invalid read from stack off ...").
    UninitRead,
    /// Stack access outside the frame ("invalid%s stack %s off=...").
    StackBounds,
    /// Stack access that is not 8-byte aligned ("misaligned ...access...").
    StackAlign,
    /// Pointer arithmetic, pointer leaks and invalid memory accesses
    /// ("... pointer arithmetic ... prohibited", "... invalid mem access ...",
    /// "R%d leaks addr ...", "R%d stack pointer arithmetic goes out of range").
    PointerArith,
    /// Helper call problems: unknown helper, wrong argument types
    /// ("invalid func ...#%d", "R%d type=... expected=...", "arg#...").
    HelperArgs,
    /// CFG violations: jump targets, subprogram boundaries
    /// ("jump out of range from insn ...", "last insn is not an exit").
    CfgJump,
    /// Loop-related rejections ("back-edge from insn ..." — unprivileged
    /// loads only; privileged loads accept back edges).
    Loop,
    /// Unreachable instructions ("unreachable insn %d").
    Unreachable,
    /// Exit-time R0 problems ("R0 not a scalar value", "cannot return
    /// stack pointer to the caller", "R0 leaks addr as return value").
    ExitR0,
    /// Exploration complexity limits ("The sequence of %d jumps is too
    /// complex.", "BPF program is too large. Processed %d insn").
    Complexity,
    /// Reference tracking problems ("Unreleased reference id=...",
    /// "release of unacquired reference", #101).
    Ref,
    /// Anything not matched yet — the raw message is kept for manual
    /// analysis and the diff whitelist (#60).
    Other,
}

/// Map a kernel verifier error message to its reason category.
///
/// The patterns are the `verbose()` formats of `kernel/bpf/verifier.c`,
/// `kernel/bpf/cfg.c` and `kernel/bpf/syscall.c` (checked against
/// upstream master). Order matters — the more specific patterns come
/// first.
pub fn categorize_reason(message: &str) -> ReasonCategory {
    let msg = message.trim();
    if msg.contains("Unreleased reference")
        || msg.contains("release of unacquired reference")
        || msg.contains("dynptr")
        || msg.contains("kfunc")
    {
        ReasonCategory::Ref
    } else if msg.contains("misaligned") {
        ReasonCategory::StackAlign
    } else if msg.contains("stack") && msg.contains("off=") && msg.contains("invalid") {
        // "invalid read/write to stack R10 off=N size=N" — out of bounds
        ReasonCategory::StackBounds
    } else if msg.contains("!read_ok") || msg.contains("invalid read from stack") {
        // "R2 !read_ok", "invalid read from stack R10 off -8+0 size 8"
        ReasonCategory::UninitRead
    } else if msg.contains("unreachable insn") {
        ReasonCategory::Unreachable
    } else if msg.contains("jump out of range")
        || msg.contains("jump into the middle")
        || msg.contains("indirect jump out of range")
        || msg.contains("last insn is not an exit")
        || msg.contains("call to invalid destination")
        || msg.contains("unwind_goto")
        || msg.contains("unwind_exit")
    {
        ReasonCategory::CfgJump
    } else if msg.contains("back-edge") || msg.contains("infinite loop detected") {
        ReasonCategory::Loop
    } else if msg.contains("leaks addr as return")
        || msg.contains("cannot return")
        || msg.contains("not a scalar")
    {
        ReasonCategory::ExitR0
    } else if msg.contains("pointer arithmetic")
        || msg.contains("pointer comparison")
        || msg.contains("invalid mem access")
        || msg.contains("leaks addr")
        || msg.contains("leaking pointer")
        || msg.contains("subtraction from stack pointer")
        || msg.contains("frame pointer is read only")
        || msg.contains("unbounded min value")
        || msg.contains("math between")
        || msg.contains("out of bounds")
        || msg.contains("pointer offset")
    {
        // "... pointer arithmetic ... prohibited", "R%d invalid mem
        // access", "math between fp pointer and N is not allowed",
        // "value N makes fp pointer be out of bounds", "fp pointer
        // offset N is not allowed" (adjust_ptr_min_max_vals /
        // check_reg_sane_offset_* family)
        ReasonCategory::PointerArith
    } else if msg.contains("variable stack access") {
        // "... variable stack access prohibited for !root"
        ReasonCategory::StackBounds
    } else if msg.contains("invalid func")
        || msg.contains("unknown func")
        || msg.contains("helper")
        || msg.contains("arg#")
        || msg.contains("expected")
        || msg.contains("Possibly NULL pointer")
    {
        ReasonCategory::HelperArgs
    } else if msg.contains("too complex")
        || msg.contains("BPF program is too large")
        || msg.contains("iteration limit")
    {
        ReasonCategory::Complexity
    } else {
        ReasonCategory::Other
    }
}

/// Extract the error `(insn_idx, message)` from a kernel verifier log —
/// `None` when the log contains no error (the program was accepted, or
/// the log was truncated).
///
/// Kernel log layout at `log_level = 1`:
///
/// ```text
/// 0: (b7) r0 = 1                  ← instruction traces ("N: (op) ...")
/// 1: (85) call unknown#99
/// invalid func unknown#99          ← the error block, printed right
///                                    after the insn that caused it
/// processed 2 insns (limit ...)   ← summary (printed for accepts too)
/// ```
///
/// The error block is everything between the last trace and the
/// summary; it can span several lines (e.g. the helper-argument
/// message "R1 type=ctx expected=" + "map_ptr"). State transitions
/// ("from X to Y: ...", log_level 2) are filtered out.
///
/// CFG-stage errors (jump out of range, unreachable insn, last insn is
/// not an exit) are detected before any instruction is traced — the log
/// holds only the error and the summary. In that case the whole log is
/// the error block and the insn index is read from the "insn N" inside
/// the message.
pub fn parse_verifier_log(log: &str) -> Option<(u32, String)> {
    let lines: Vec<&str> = log.lines().collect();
    let is_summary = |t: &str| {
        t.is_empty()
            || t.starts_with("processed ")
            || t.starts_with("verification time ")
            || t.starts_with("stack depth ")
            || t.starts_with("insns processed ")
    };
    let is_trace = |t: &str| {
        let (num, rest) = t.trim().split_once(':').unwrap_or(("", ""));
        rest.trim_start().starts_with('(') && num.parse::<u32>().is_ok()
    };
    // the last insn trace line ("N: (op) ...")
    let last_trace = lines.iter().rposition(|l| is_trace(l.trim()));
    // everything between the last trace and the summary is the error;
    // without traces (CFG-stage errors) the whole log minus the summary
    // is the error
    let error_lines = match last_trace {
        Some(pos) => &lines[pos + 1..],
        None => &lines[..],
    };
    let message: String = error_lines
        .iter()
        .filter(|l| {
            let t = l.trim();
            !is_summary(t) && !is_trace(t) && !t.starts_with("from ")
        })
        .map(|l| l.trim())
        .collect::<Vec<_>>()
        .join(" ");
    if message.is_empty() {
        return None;
    }
    let insn_idx = match last_trace {
        Some(pos) => lines[pos]
            .trim()
            .split_once(':')
            .and_then(|(num, _)| num.parse::<u32>().ok())
            .unwrap_or(0),
        // CFG-stage errors embed the insn index in the message
        None => message
            .split_whitespace()
            .zip(message.split_whitespace().skip(1))
            .find(|(w, _)| *w == "insn")
            .and_then(|(_, next)| next.trim_end_matches(',').parse::<u32>().ok())
            .unwrap_or(0),
    };
    Some((insn_idx, message))
}

// ── Level-2 verifier claim parsing (P0-2) ───────────────────────────────

use std::collections::BTreeMap;

/// Known bits of a scalar/offset value (`var_off`): `mask` bits are unknown,
/// bits where `mask` is 0 must equal `value`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ClaimTnum {
    pub value: u64,
    pub mask: u64,
}

/// Parsed scalar/offset bounds. `None` means the kernel omitted the field
/// (its default bound is unconstrained).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ClaimRange {
    pub smin: Option<i64>,
    pub smax: Option<i64>,
    pub umin: Option<u64>,
    pub umax: Option<u64>,
    pub smin32: Option<i32>,
    pub smax32: Option<i32>,
    pub umin32: Option<u32>,
    pub umax32: Option<u32>,
    pub tnum: Option<ClaimTnum>,
}

/// A parsed verifier claim for one register.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClaimValue {
    /// A constant scalar / bare number.
    Constant(u64),
    /// `scalar(...)` or `scalar()` (fully unknown).
    Scalar(ClaimRange),
    /// A pointer type: `fp0`, `ctx()`, `map_value(imm=...)`, ...
    Pointer {
        kind: String,
        offset: Option<ClaimRange>,
        imm: Option<i64>,
        extra: String,
    },
    /// The value could not be parsed; claim checking must skip it.
    Unparsed(String),
}

/// One register claim parsed from a verifier state line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegClaim {
    pub reg: u8,
    pub value: ClaimValue,
    /// Raw state token, e.g. `R2=scalar(smin=0,...)`.
    pub raw: String,
    /// 1-based source line in the verifier log.
    pub source_line: usize,
}

/// Whether a state claim is a pre-state, a `from` transition state, or the
/// trailing post-state of an instruction trace line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClaimPoint {
    Pre,
    From,
    Post,
}

/// One verified register state at a pc/frame/point.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateClaim {
    pub pc: u32,
    pub frame: u8,
    pub point: ClaimPoint,
    pub speculative: bool,
    /// Full carried-forward register claims for this state.
    pub regs: Vec<RegClaim>,
    /// 1-based line of the state dump in the verifier log.
    pub raw_line: usize,
}

/// Result of parsing the level-2 state claims from a verifier log.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedClaims {
    pub states: Vec<StateClaim>,
    pub warnings: Vec<String>,
    /// True when the log lacks a summary or starts mid-stream; checkers must
    /// fail closed and skip claim comparison.
    pub truncated_or_incomplete: bool,
}

fn is_summary_line(t: &str) -> bool {
    t.starts_with("processed ")
        || t.starts_with("verification time ")
        || t.starts_with("stack depth ")
        || t.starts_with("insns processed ")
        || t.starts_with("max_states_per_insn ")
}

fn is_heading_line(t: &str) -> bool {
    t == "caller:"
        || t == "callee:"
        || t == "returning from callee:"
        || t.starts_with("to caller at ")
        || t.starts_with("caller:")
        || t.starts_with("callee:")
}

fn split_top_level(s: &str, sep: char) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                if depth > 0 {
                    depth -= 1;
                }
            }
            c if c == sep && depth == 0 => {
                out.push(&s[start..i]);
                start = i + ch.len_utf8();
            }
            _ => {}
        }
    }
    out.push(&s[start..]);
    out
}

fn split_first_top_level(s: &str, sep: char) -> Option<(&str, &str)> {
    let mut depth = 0i32;
    for (i, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                if depth > 0 {
                    depth -= 1;
                }
            }
            c if c == sep && depth == 0 => return Some((&s[..i], &s[i + 1..])),
            _ => {}
        }
    }
    None
}

fn split_top_level_once(s: &str, sep: char) -> Option<(&str, &str)> {
    split_first_top_level(s, sep)
}

fn split_state_tokens(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut start: Option<usize> = None;
    for (i, ch) in s.char_indices() {
        match ch {
            '(' => {
                if start.is_none() {
                    start = Some(i);
                }
                depth += 1;
            }
            ')' => {
                if depth > 0 {
                    depth -= 1;
                }
                if start.is_none() {
                    start = Some(i);
                }
            }
            c if c.is_whitespace() && depth == 0 => {
                if let Some(st) = start.take() {
                    out.push(&s[st..i]);
                }
            }
            _ => {
                if start.is_none() {
                    start = Some(i);
                }
            }
        }
    }
    if let Some(st) = start {
        out.push(&s[st..]);
    }
    out
}

fn outer_parens_match(s: &str) -> bool {
    let mut depth = 0i32;
    let mut first_close = None;
    for (i, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth < 0 {
                    return false;
                }
                if depth == 0 && first_close.is_none() {
                    first_close = Some(i);
                }
            }
            _ => {}
        }
    }
    depth == 0 && first_close == Some(s.len().saturating_sub(1))
}

fn parse_hex_u64(s: &str) -> Option<u64> {
    let h = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X"))?;
    if h.is_empty() {
        return None;
    }
    u64::from_str_radix(h, 16).ok()
}

fn parse_s64_literal(s: &str) -> Option<i64> {
    let s = s.trim();
    if let Some(h) = s.strip_prefix("-0x").or_else(|| s.strip_prefix("-0X")) {
        let u = u64::from_str_radix(h, 16).ok()?;
        return Some((u as i64).wrapping_neg());
    }
    if let Some(u) = parse_hex_u64(s) {
        return Some(u as i64);
    }
    s.parse::<i64>().ok()
}

fn parse_u64_literal(s: &str) -> Option<u64> {
    let s = s.trim();
    if let Some(u) = parse_hex_u64(s) {
        return Some(u);
    }
    if s.starts_with('-') {
        return None;
    }
    s.parse::<u64>().ok()
}

fn parse_s32_literal(s: &str) -> Option<i32> {
    let s = s.trim();
    if let Some(u) = parse_hex_u64(s) {
        if u > u32::MAX as u64 {
            return None;
        }
        return Some((u as u32) as i32);
    }
    s.parse::<i32>().ok()
}

fn parse_u32_literal(s: &str) -> Option<u32> {
    let s = s.trim();
    if let Some(u) = parse_hex_u64(s) {
        if u > u32::MAX as u64 {
            return None;
        }
        return Some(u as u32);
    }
    s.parse::<u32>().ok()
}

fn parse_constant_literal(s: &str) -> Option<u64> {
    let s = s.trim();
    if s.is_empty() || s.starts_with("0x") || s.starts_with("0X") {
        return if s.is_empty() { None } else { parse_hex_u64(s) };
    }
    if s.starts_with('-') {
        if let Some(v) = parse_s64_literal(s) {
            return Some(v as u64);
        }
        return s.parse::<i64>().ok().map(|v| v as u64);
    }
    if let Ok(u) = s.parse::<u64>() {
        return Some(u);
    }
    s.parse::<i64>().ok().map(|v| v as u64)
}

#[derive(Clone, Copy)]
enum RangeField {
    Smin,
    Smax,
    Umin,
    Umax,
    Smin32,
    Smax32,
    Umin32,
    Umax32,
    Tnum,
}

fn range_field(name: &str) -> Option<RangeField> {
    match name {
        "smin" => Some(RangeField::Smin),
        "smax" => Some(RangeField::Smax),
        "umin" => Some(RangeField::Umin),
        "umax" => Some(RangeField::Umax),
        "smin32" => Some(RangeField::Smin32),
        "smax32" => Some(RangeField::Smax32),
        "umin32" => Some(RangeField::Umin32),
        "umax32" => Some(RangeField::Umax32),
        "var_off" => Some(RangeField::Tnum),
        _ => None,
    }
}

fn parse_tnum_field(v: &str) -> Option<ClaimTnum> {
    let v = v.trim();
    if v.starts_with('(') {
        if !v.ends_with(')') || !outer_parens_match(v) {
            return None;
        }
        let inner = &v[1..v.len() - 1];
        let parts = split_top_level(inner, ';');
        if parts.len() != 2 {
            return None;
        }
        let value = parse_u64_literal(parts[0].trim())?;
        let mask = parse_u64_literal(parts[1].trim())?;
        Some(ClaimTnum { value, mask })
    } else {
        let value = parse_u64_literal(v)?;
        Some(ClaimTnum { value, mask: 0 })
    }
}

fn apply_range_field(range: &mut ClaimRange, field: RangeField, value: &str) -> Result<(), String> {
    let v = value.trim();
    match field {
        RangeField::Smin => {
            range.smin =
                Some(parse_s64_literal(v).ok_or_else(|| format!("invalid smin value `{v}`"))?)
        }
        RangeField::Smax => {
            range.smax =
                Some(parse_s64_literal(v).ok_or_else(|| format!("invalid smax value `{v}`"))?)
        }
        RangeField::Umin => {
            range.umin =
                Some(parse_u64_literal(v).ok_or_else(|| format!("invalid umin value `{v}`"))?)
        }
        RangeField::Umax => {
            range.umax =
                Some(parse_u64_literal(v).ok_or_else(|| format!("invalid umax value `{v}`"))?)
        }
        RangeField::Smin32 => {
            range.smin32 =
                Some(parse_s32_literal(v).ok_or_else(|| format!("invalid smin32 value `{v}`"))?)
        }
        RangeField::Smax32 => {
            range.smax32 =
                Some(parse_s32_literal(v).ok_or_else(|| format!("invalid smax32 value `{v}`"))?)
        }
        RangeField::Umin32 => {
            range.umin32 =
                Some(parse_u32_literal(v).ok_or_else(|| format!("invalid umin32 value `{v}`"))?)
        }
        RangeField::Umax32 => {
            range.umax32 =
                Some(parse_u32_literal(v).ok_or_else(|| format!("invalid umax32 value `{v}`"))?)
        }
        RangeField::Tnum => {
            range.tnum =
                Some(parse_tnum_field(v).ok_or_else(|| format!("invalid var_off value `{v}`"))?)
        }
    }
    Ok(())
}

fn parse_range_fields(inner: &str) -> Result<ClaimRange, String> {
    let mut range = ClaimRange::default();
    for field in split_top_level(inner, ',') {
        let f = field.trim();
        if f.is_empty() {
            continue;
        }
        let parts = split_top_level(f, '=');
        if parts.len() < 2 {
            return Err(format!("malformed scalar field `{f}`"));
        }
        let value = parts[parts.len() - 1].trim();
        for name in &parts[..parts.len() - 1] {
            let n = name.trim();
            // `step=BASE+STEP` (kernel/bpf/log.c:695) and `base=N` are a
            // lattice hint narrowing which values inside [smin, smax] are
            // reachable. Ignoring them keeps the printed ranges a superset
            // of reachable values, so claim checking stays sound (no false
            // positives) at the cost of some missed detections. Treating
            // them as unknown instead made the whole claim `Unparsed`, which
            // narrowed the union-of-claims and produced false mismatches:
            // e.g. `R3=scalar(...,step=0+2)` plus a stale `R3=0` claim was
            // reported against a runtime R3=2 on a loop re-entry path.
            if n == "step" || n == "base" {
                continue;
            }
            let Some(rf) = range_field(n) else {
                return Err(format!("unknown scalar field `{n}`"));
            };
            apply_range_field(&mut range, rf, value)?;
        }
    }
    Ok(range)
}

fn parse_pointer_attrs(inner: &str) -> Result<(ClaimRange, Option<i64>), String> {
    let mut range = ClaimRange::default();
    let mut imm = None;
    for field in split_top_level(inner, ',') {
        let f = field.trim();
        if f.is_empty() {
            continue;
        }
        let parts = split_top_level(f, '=');
        if parts.len() < 2 {
            continue;
        }
        let value = parts[parts.len() - 1].trim();
        for name in &parts[..parts.len() - 1] {
            let n = name.trim();
            if n == "imm" {
                imm = Some(
                    parse_s64_literal(value)
                        .ok_or_else(|| format!("invalid imm value `{value}`"))?,
                );
            } else if let Some(rf) = range_field(n) {
                apply_range_field(&mut range, rf, value)?;
            }
            // Other pointer attributes (ks, vs, id, sz, r, step, ...) are
            // metadata and are intentionally ignored.
        }
    }
    Ok((range, imm))
}

fn range_has_any(range: &ClaimRange) -> bool {
    range.smin.is_some()
        || range.smax.is_some()
        || range.umin.is_some()
        || range.umax.is_some()
        || range.smin32.is_some()
        || range.smax32.is_some()
        || range.umin32.is_some()
        || range.umax32.is_some()
        || range.tnum.is_some()
}

fn exact_offset_range(off: i64) -> ClaimRange {
    ClaimRange {
        smin: Some(off),
        smax: Some(off),
        ..ClaimRange::default()
    }
}

fn parse_fp_pointer(s: &str) -> Result<ClaimValue, String> {
    let mut rest = &s[2..];
    if let Some(after) = rest.strip_prefix('[') {
        let Some(end) = after.find(']') else {
            return Err(format!("malformed fp frame in `{s}`"));
        };
        let frameno = &after[..end];
        if frameno.is_empty() || !frameno.chars().all(|c| c.is_ascii_digit()) {
            return Err(format!("malformed fp frame in `{s}`"));
        }
        rest = &after[end + 1..];
    }
    if rest.starts_with('(') {
        if !rest.ends_with(')') || !outer_parens_match(rest) {
            return Err(format!("malformed fp value `{s}`"));
        }
        let inner = &rest[1..rest.len() - 1];
        let (range, imm) = parse_pointer_attrs(inner)?;
        let offset = if range_has_any(&range) {
            Some(range)
        } else {
            imm.map(exact_offset_range)
        };
        Ok(ClaimValue::Pointer {
            kind: "fp".to_string(),
            offset,
            imm,
            extra: inner.to_string(),
        })
    } else {
        let off = parse_s64_literal(rest).ok_or_else(|| format!("malformed fp value `{s}`"))?;
        Ok(ClaimValue::Pointer {
            kind: "fp".to_string(),
            offset: Some(exact_offset_range(off)),
            imm: Some(off),
            extra: String::new(),
        })
    }
}

fn parse_pointer_value(s: &str) -> Result<ClaimValue, String> {
    let is_fp = s.starts_with("fp")
        && match s.as_bytes().get(2) {
            None => true,
            Some(b'(') | Some(b'[') | Some(b'-') | Some(b'+') => true,
            Some(b) => b.is_ascii_digit(),
        };
    if is_fp {
        return parse_fp_pointer(s);
    }
    let (ident, rest) = match s.find('(') {
        Some(i) => (&s[..i], &s[i..]),
        None => (s, ""),
    };
    if ident.is_empty() || !ident.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Err(format!("invalid value `{s}`"));
    }
    if rest.is_empty() {
        return Ok(ClaimValue::Pointer {
            kind: ident.to_string(),
            offset: None,
            imm: None,
            extra: String::new(),
        });
    }
    if !rest.starts_with('(') || !rest.ends_with(')') || !outer_parens_match(rest) {
        return Err(format!("malformed pointer value `{s}`"));
    }
    let inner = &rest[1..rest.len() - 1];
    let (range, imm) = parse_pointer_attrs(inner)?;
    let offset = if range_has_any(&range) {
        Some(range)
    } else {
        imm.map(exact_offset_range)
    };
    Ok(ClaimValue::Pointer {
        kind: ident.to_string(),
        offset,
        imm,
        extra: inner.to_string(),
    })
}

fn parse_claim_value(raw: &str) -> Result<ClaimValue, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("empty value".to_string());
    }
    if let Some(v) = parse_constant_literal(s) {
        return Ok(ClaimValue::Constant(v));
    }
    if s == "scalar" {
        return Ok(ClaimValue::Scalar(ClaimRange::default()));
    }
    if s.starts_with("scalar(") {
        let rest = &s["scalar".len()..];
        if !rest.ends_with(')') || !outer_parens_match(rest) {
            return Err(format!("malformed scalar `{s}`"));
        }
        let inner = &rest[1..rest.len() - 1];
        let range = parse_range_fields(inner)?;
        return Ok(ClaimValue::Scalar(range));
    }
    parse_pointer_value(s)
}

fn is_reg_lhs(lhs: &str) -> bool {
    match lhs.strip_prefix('R') {
        Some(digits) => !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()),
        None => false,
    }
}

fn looks_like_state(s: &str) -> bool {
    let t = s.trim();
    if let Some(rest) = t.strip_prefix("frame")
        && let Some((digits, _)) = rest.split_once(':')
        && !digits.is_empty()
        && digits.chars().all(|c| c.is_ascii_digit())
    {
        return true;
    }
    split_state_tokens(t).iter().any(|tok| {
        if let Some((lhs, _)) = split_top_level_once(tok, '=') {
            let lhs = lhs.trim();
            if is_reg_lhs(lhs) {
                return true;
            }
            if let Some(after) = lhs.strip_prefix("fp")
                && (after.starts_with('-')
                    || after.starts_with('[')
                    || after.starts_with('(')
                    || after.chars().next().is_some_and(|c| c.is_ascii_digit()))
            {
                return true;
            }
        }
        false
    })
}

fn parse_state_line(s: &str, lineno: usize, warnings: &mut Vec<String>) -> (u8, Vec<RegClaim>) {
    let mut rest = s.trim();
    let mut frame = 0u8;
    if let Some(after) = rest.strip_prefix("frame")
        && let Some((digits, tail)) = after.split_once(':')
        && !digits.is_empty()
        && digits.chars().all(|c| c.is_ascii_digit())
        && let Ok(f) = digits.parse::<u8>()
    {
        frame = f;
        rest = tail.trim_start();
    }
    let mut regs = Vec::new();
    for token in split_state_tokens(rest) {
        let Some((lhs, rhs)) = split_top_level_once(token, '=') else {
            continue;
        };
        let lhs = lhs.trim();
        if !is_reg_lhs(lhs) {
            // Stack slots (`fp-8=...`), refs, loop_stack and other metadata
            // are outside the register-claim surface.
            continue;
        }
        let digits = &lhs[1..];
        let Ok(reg) = digits.parse::<u8>() else {
            warnings.push(format!("line {lineno}: invalid register `{lhs}`"));
            continue;
        };
        if reg > 10 {
            warnings.push(format!("line {lineno}: ignoring register R{reg}"));
            continue;
        }
        let value = match parse_claim_value(rhs) {
            Ok(v) => v,
            Err(e) => {
                warnings.push(format!("line {lineno}: {token}: {e}"));
                ClaimValue::Unparsed(rhs.trim().to_string())
            }
        };
        regs.push(RegClaim {
            reg,
            value,
            raw: token.to_string(),
            source_line: lineno,
        });
    }
    (frame, regs)
}

#[allow(clippy::too_many_arguments)]
fn apply_state_claim(
    frames: &mut BTreeMap<u8, BTreeMap<u8, RegClaim>>,
    states: &mut Vec<StateClaim>,
    pc: u32,
    frame: u8,
    point: ClaimPoint,
    speculative: bool,
    raw_line: usize,
    parsed: Vec<RegClaim>,
    replace: bool,
) {
    if replace {
        frames.insert(frame, BTreeMap::new());
    }
    let map = frames.entry(frame).or_default();
    for rc in parsed {
        map.insert(rc.reg, rc);
    }
    let regs = map.values().cloned().collect();
    states.push(StateClaim {
        pc,
        frame,
        point,
        speculative,
        regs,
        raw_line,
    });
}

fn parse_from_line(t: &str) -> Option<(u32, bool, &str)> {
    let (prefix, rest) = t.split_once(':')?;
    let toks: Vec<&str> = prefix.split_whitespace().collect();
    if toks.len() < 4 || toks[0] != "from" || toks[2] != "to" {
        return None;
    }
    toks[1].parse::<i64>().ok()?;
    let to = toks[3].parse::<i64>().ok()?;
    if !(0..=u32::MAX as i64).contains(&to) {
        return None;
    }
    let speculative = prefix
        .split_whitespace()
        .skip(4)
        .any(|w| w.contains("speculative"));
    Some((to as u32, speculative, rest))
}

fn split_num_colon(t: &str) -> Option<(u32, &str)> {
    let (num, rest) = t.split_once(':')?;
    if num.is_empty() || !num.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some((num.parse::<u32>().ok()?, rest.trim_start()))
}

/// Parse level-2 verifier state claims from a full kernel verifier log.
///
/// Handles `from X to Y: state`, instruction trace lines with a trailing
/// `; state` post-state, standalone `N: state` pre-state deltas, and frame
/// prefixes. Malformed claims become [`ClaimValue::Unparsed`] and incomplete
/// logs set [`ParsedClaims::truncated_or_incomplete`]; the parser never
/// panics on arbitrary input.
pub fn parse_verifier_claims(log: &str) -> ParsedClaims {
    let mut out = ParsedClaims::default();
    let mut frames: BTreeMap<u8, BTreeMap<u8, RegClaim>> = BTreeMap::new();
    let mut has_summary = false;
    let mut first_pc: Option<u32> = None;

    for (idx, raw_line) in log.lines().enumerate() {
        let lineno = idx + 1;
        let t = raw_line.trim();
        if t.is_empty() {
            continue;
        }
        if is_summary_line(t) {
            has_summary = true;
            continue;
        }
        if is_heading_line(t) {
            continue;
        }
        if t.starts_with("from ") {
            match parse_from_line(t) {
                Some((pc, speculative, state)) => {
                    if first_pc.is_none() {
                        first_pc = Some(pc);
                    }
                    let (frame, regs) = parse_state_line(state, lineno, &mut out.warnings);
                    apply_state_claim(
                        &mut frames,
                        &mut out.states,
                        pc,
                        frame,
                        ClaimPoint::From,
                        speculative,
                        lineno,
                        regs,
                        true,
                    );
                }
                None => out
                    .warnings
                    .push(format!("line {lineno}: malformed from-state `{t}`")),
            }
            continue;
        }
        if let Some((pc, content)) = split_num_colon(t) {
            if content.starts_with('(') {
                // Instruction trace line; optional `; state` post-state.
                if first_pc.is_none() {
                    first_pc = Some(pc);
                }
                if let Some((_, state)) = split_first_top_level(content, ';')
                    && !state.trim().is_empty()
                {
                    let (frame, regs) = parse_state_line(state, lineno, &mut out.warnings);
                    apply_state_claim(
                        &mut frames,
                        &mut out.states,
                        pc,
                        frame,
                        ClaimPoint::Post,
                        false,
                        lineno,
                        regs,
                        false,
                    );
                }
                continue;
            }
            if looks_like_state(content) {
                if first_pc.is_none() {
                    first_pc = Some(pc);
                }
                let (frame, regs) = parse_state_line(content, lineno, &mut out.warnings);
                apply_state_claim(
                    &mut frames,
                    &mut out.states,
                    pc,
                    frame,
                    ClaimPoint::Pre,
                    false,
                    lineno,
                    regs,
                    false,
                );
            }
            continue;
        }
        // Diagnostic/error/unknown lines are ignored.
    }

    if !has_summary {
        out.truncated_or_incomplete = true;
    }
    if first_pc.is_some_and(|pc| pc > 0) {
        out.truncated_or_incomplete = true;
    }
    out
}

// ── Unit tests ────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // Sample logs modeled on the kernel's actual output formats
    // (verifier.c / cfg.c / syscall.c message strings).

    #[test]
    fn categorize_unknown_helper() {
        assert_eq!(
            categorize_reason("invalid func unknown#99"),
            ReasonCategory::HelperArgs
        );
        assert_eq!(
            categorize_reason("program of this type cannot use helper bpf_get_prandom_u32#7"),
            ReasonCategory::HelperArgs
        );
    }

    #[test]
    fn categorize_uninit_read() {
        assert_eq!(categorize_reason("R2 !read_ok"), ReasonCategory::UninitRead);
        assert_eq!(
            categorize_reason("invalid read from stack off -8+0 size 8"),
            ReasonCategory::UninitRead
        );
    }

    #[test]
    fn categorize_stack() {
        assert_eq!(
            categorize_reason("invalid stack off=-520 size=8"),
            ReasonCategory::StackBounds
        );
        assert_eq!(
            categorize_reason("invalid write to stack R10 off=-520 size=8"),
            ReasonCategory::StackBounds
        );
        assert_eq!(
            categorize_reason("invalid read from stack R10 off=8 size=8"),
            ReasonCategory::StackBounds
        );
        assert_eq!(
            categorize_reason("misaligned stack access off 0+-4 size 8"),
            ReasonCategory::StackAlign
        );
        // the uninitialized-slot form carries the offset as "off -8+0"
        // (no '='): bounds are fine, the slot was never written
        assert_eq!(
            categorize_reason("invalid read from stack R10 off -8+0 size 8"),
            ReasonCategory::UninitRead
        );
    }

    #[test]
    fn categorize_pointer() {
        assert_eq!(
            categorize_reason("R1 pointer arithmetic on ctx prohibited"),
            ReasonCategory::PointerArith
        );
        assert_eq!(
            categorize_reason("R1 stack pointer arithmetic goes out of range, prohibited for null"),
            ReasonCategory::PointerArith
        );
        assert_eq!(
            categorize_reason("R2 invalid mem access 'map_value'"),
            ReasonCategory::PointerArith
        );
        assert_eq!(
            categorize_reason("leaking pointer from stack off -8"),
            ReasonCategory::PointerArith
        );
    }

    #[test]
    fn categorize_helper_args() {
        assert_eq!(
            categorize_reason("R1 type=ctx expected=map_ptr"),
            ReasonCategory::HelperArgs
        );
        assert_eq!(
            categorize_reason("arg#0 expected pointer to map, got ctx"),
            ReasonCategory::HelperArgs
        );
    }

    #[test]
    fn categorize_cfg_and_unreachable() {
        assert_eq!(
            categorize_reason("jump out of range from insn 1 to 101"),
            ReasonCategory::CfgJump
        );
        assert_eq!(
            categorize_reason("last insn is not an exit or jmp"),
            ReasonCategory::CfgJump
        );
        assert_eq!(
            categorize_reason("jump to unwind_goto at insn 3"),
            ReasonCategory::CfgJump
        );
        assert_eq!(
            categorize_reason(
                "unwind_goto at insn 1 doesn't follow a call of a subprog or of a helper with a callback"
            ),
            ReasonCategory::CfgJump
        );
        assert_eq!(
            categorize_reason("unreachable insn 2"),
            ReasonCategory::Unreachable
        );
    }

    #[test]
    fn categorize_loop_and_complexity() {
        assert_eq!(
            categorize_reason("back-edge from insn 1 to 0"),
            ReasonCategory::Loop
        );
        assert_eq!(
            categorize_reason(
                "infinite loop detected at insn 0 cur state: R10=fp0 old state: R10=fp0"
            ),
            ReasonCategory::Loop
        );
        assert_eq!(
            categorize_reason("The sequence of 2049 jumps is too complex."),
            ReasonCategory::Complexity
        );
        assert_eq!(
            categorize_reason("BPF program is too large. Processed 1000001 insn"),
            ReasonCategory::Complexity
        );
    }

    #[test]
    fn categorize_privileged_messages() {
        // messages observed on privileged loads (bpf-next, 2026-08)
        assert_eq!(
            categorize_reason("frame pointer is read only"),
            ReasonCategory::PointerArith
        );
        assert_eq!(
            categorize_reason(
                "math between fp pointer and register with unbounded min value is not allowed"
            ),
            ReasonCategory::PointerArith
        );
        assert_eq!(
            categorize_reason("math between fp pointer and 2147483647 is not allowed"),
            ReasonCategory::PointerArith
        );
        assert_eq!(
            categorize_reason("value -9223372035854775808 makes fp pointer be out of bounds"),
            ReasonCategory::PointerArith
        );
        assert_eq!(
            categorize_reason("fp pointer offset 2147483648 is not allowed"),
            ReasonCategory::PointerArith
        );
        assert_eq!(
            categorize_reason("R1 32-bit pointer arithmetic prohibited"),
            ReasonCategory::PointerArith
        );
    }

    #[test]
    fn r0_prefixed_pointer_errors_keep_pointer_category() {
        assert_eq!(
            categorize_reason("R0 invalid mem access 'scalar'"),
            ReasonCategory::PointerArith
        );
        assert_eq!(
            categorize_reason("R0 pointer arithmetic prohibited"),
            ReasonCategory::PointerArith
        );
    }

    #[test]
    fn categorize_exit_r0() {
        assert_eq!(
            categorize_reason("R0 not a scalar value"),
            ReasonCategory::ExitR0
        );
        assert_eq!(
            categorize_reason("cannot return stack pointer to the caller"),
            ReasonCategory::ExitR0
        );
        assert_eq!(
            categorize_reason("R0 leaks addr as return value"),
            ReasonCategory::ExitR0
        );
        // leaks into memory are pointer problems, not exit problems
        assert_eq!(
            categorize_reason("R3 leaks addr into mem"),
            ReasonCategory::PointerArith
        );
    }

    #[test]
    fn parse_accept_log_returns_none() {
        // an accepted program's log ends with the summary line only
        let log = "\
0: (b7) r0 = 1
1: (95) exit
processed 2 insns (limit 1000000) max_states_per_insn 0 total_states 0 peak_states 0 mark_read 0
";
        assert_eq!(parse_verifier_log(log), None);
    }

    #[test]
    fn parse_reject_log_unknown_helper() {
        let log = "\
0: (85) call unknown#99
invalid func unknown#99
processed 1 insns (limit 1000000) max_states_per_insn 0 total_states 0 peak_states 0 mark_read 0
";
        let (insn_idx, message) = parse_verifier_log(log).expect("error line");
        assert_eq!(insn_idx, 0);
        assert_eq!(message, "invalid func unknown#99");
    }

    #[test]
    fn parse_reject_log_uninit() {
        let log = "\
0: (b7) r0 = 1
1: (bf) r2 = r0
2: (95) exit
R2 !read_ok
processed 3 insns (limit 1000000) max_states_per_insn 0 total_states 0 peak_states 0 mark_read 0
";
        let (insn_idx, message) = parse_verifier_log(log).expect("error line");
        assert_eq!(insn_idx, 2);
        assert_eq!(message, "R2 !read_ok");
        assert_eq!(categorize_reason(&message), ReasonCategory::UninitRead);
    }

    #[test]
    fn parse_reject_log_unreachable() {
        // the error mentions its own insn index; the trace scan finds
        // the last traced insn, which is the same one here
        let log = "\
0: (b7) r0 = 1
1: (05) goto pc+0
2: (95) exit
unreachable insn 2
processed 3 insns (limit 1000000) max_states_per_insn 0 total_states 0 peak_states 0 mark_read 0
";
        let (insn_idx, message) = parse_verifier_log(log).expect("error line");
        assert_eq!(insn_idx, 2);
        assert_eq!(message, "unreachable insn 2");
    }

    #[test]
    fn parse_reject_log_with_state_dumps() {
        // log_level 2 adds "N: R..." register dumps and "from X to Y:"
        // state transitions before the failing trace — the error block
        // is still identified by the last trace line
        let log = "\
0: R1=ctx() R10=fp0
0: (b7) r0 = 1
1: R0=scalar() R10=fp0
from 1 to 2: R0=scalar() R10=fp0
1: (79) r0 = *(u64 *)(r10 -8)
invalid read from stack off -8+0 size 8
processed 2 insns (limit 1000000) max_states_per_insn 0 total_states 0 peak_states 0 mark_read 1
";
        let (insn_idx, message) = parse_verifier_log(log).expect("error line");
        assert_eq!(insn_idx, 1);
        assert_eq!(message, "invalid read from stack off -8+0 size 8");
    }

    #[test]
    fn parse_reject_log_multiline_error() {
        // the helper-argument message is printed in two parts:
        // "R1 type=ctx expected=" + "map_ptr"
        let log = "\
0: (85) call map_lookup_elem#1
R1 type=ctx expected=
map_ptr
processed 1 insns (limit 1000000) max_states_per_insn 0 total_states 0 peak_states 0 mark_read 0
";
        let (insn_idx, message) = parse_verifier_log(log).expect("error block");
        assert_eq!(insn_idx, 0);
        assert!(message.contains("R1 type=ctx expected="), "{}", message);
        assert!(message.contains("map_ptr"), "{}", message);
        assert_eq!(categorize_reason(&message), ReasonCategory::HelperArgs);
    }

    #[test]
    fn parse_cfg_stage_error_without_traces() {
        // CFG-stage errors are detected before any instruction is
        // traced — the log has no "N: (op) ..." lines at all
        let log = "\
unreachable insn 2
processed 3 insns (limit 1000000) max_states_per_insn 0 total_states 0 peak_states 0 mark_read 0
";
        let (insn_idx, message) = parse_verifier_log(log).expect("error");
        assert_eq!(insn_idx, 2);
        assert_eq!(message, "unreachable insn 2");

        let log = "\
jump out of range from insn 1 to 101
processed 2 insns (limit 1000000) max_states_per_insn 0 total_states 0 peak_states 0 mark_read 0
";
        let (insn_idx, message) = parse_verifier_log(log).expect("error");
        assert_eq!(insn_idx, 1);
        assert_eq!(categorize_reason(&message), ReasonCategory::CfgJump);

        let log = "\
last insn is not an exit or jmp
processed 1 insns (limit 1000000) max_states_per_insn 0 total_states 0 peak_states 0 mark_read 0
";
        let (_, message) = parse_verifier_log(log).expect("error");
        assert_eq!(categorize_reason(&message), ReasonCategory::CfgJump);
    }

    #[test]
    fn parse_empty_log_returns_none() {
        assert_eq!(parse_verifier_log(""), None);
        assert_eq!(
            parse_verifier_log("processed 1 insns (limit 1000000)"),
            None
        );
    }
    fn find_state(parsed: &ParsedClaims, pc: u32, frame: u8, point: ClaimPoint) -> &StateClaim {
        parsed
            .states
            .iter()
            .find(|st| st.pc == pc && st.frame == frame && st.point == point)
            .unwrap_or_else(|| panic!("missing state pc={pc} frame={frame} point={point:?}"))
    }

    fn reg(state: &StateClaim, reg: u8) -> &ClaimValue {
        &state
            .regs
            .iter()
            .find(|r| r.reg == reg)
            .unwrap_or_else(|| panic!("missing r{reg}"))
            .value
    }

    #[test]
    fn parse_claims_level2_full_log() {
        let log = "\
from -1 to 0: R10=fp0
0: R10=fp0
0: (b7) r2 = 7                        ; R2=7
1: (61) r2 = *(u32 *)(r10 -4)         ; R2=scalar(smin=smin32=0,smax=umax=smax32=umax32=0xffff,var_off=(0x0; 0xffff)) R10=fp0 fp-8=mmmm????
from 4 to 3 (speculative execution): frame1: R1=map_value(ks=4,vs=8,imm=8) R2=0xffffffff80000000 refs=1 cb
processed 2 insns (limit 1000000) max_states_per_insn 0 total_states 0 peak_states 0 mark_read 1
";
        let parsed = parse_verifier_claims(log);
        assert!(!parsed.truncated_or_incomplete, "{:?}", parsed.warnings);
        assert!(parsed.warnings.is_empty(), "{:?}", parsed.warnings);

        let from0 = find_state(&parsed, 0, 0, ClaimPoint::From);
        assert!(!from0.speculative);
        assert_eq!(
            *reg(from0, 10),
            ClaimValue::Pointer {
                kind: "fp".into(),
                offset: Some(ClaimRange {
                    smin: Some(0),
                    smax: Some(0),
                    ..Default::default()
                }),
                imm: Some(0),
                extra: String::new()
            }
        );

        let post0 = find_state(&parsed, 0, 0, ClaimPoint::Post);
        assert_eq!(*reg(post0, 2), ClaimValue::Constant(7));
        // unchanged R10 is carried forward from the previous state
        assert!(matches!(reg(post0, 10), ClaimValue::Pointer { kind, .. } if kind == "fp"));

        let post1 = find_state(&parsed, 1, 0, ClaimPoint::Post);
        assert_eq!(
            *reg(post1, 2),
            ClaimValue::Scalar(ClaimRange {
                smin: Some(0),
                smax: Some(0xffff),
                umin: None,
                umax: Some(0xffff),
                smin32: Some(0),
                smax32: Some(0xffff),
                umin32: None,
                umax32: Some(0xffff),
                tnum: Some(ClaimTnum {
                    value: 0,
                    mask: 0xffff
                }),
            })
        );
        // stack slot `fp-8` is ignored, never a register claim
        assert!(post1.regs.iter().all(|r| r.reg <= 10));

        let spec = find_state(&parsed, 3, 1, ClaimPoint::From);
        assert!(spec.speculative);
        assert_eq!(
            *reg(spec, 1),
            ClaimValue::Pointer {
                kind: "map_value".into(),
                offset: Some(ClaimRange {
                    smin: Some(8),
                    smax: Some(8),
                    ..Default::default()
                }),
                imm: Some(8),
                extra: "ks=4,vs=8,imm=8".into()
            }
        );
        assert_eq!(*reg(spec, 2), ClaimValue::Constant(0xffff_ffff_8000_0000));
    }

    #[test]
    fn parse_claims_signed_pointers_and_unknown_scalar() {
        let log = "\
from -1 to 0: R1=fp-8 R2=fp[1]-16 R3=scalar() R4=-2147483648 R5=scalar(smin=-2,smin32=0xfffffffe,smax=0x7fff,smax32=-32768,umin=1,umax=0xffffffffffffffff) R6=ctx() R7=map_ptr(ks=4,vs=8) R8=pkt(r=64) R9=dynptr_ptr(id=1) R10=fp0
0: (95) exit
processed 1 insns (limit 1000000) max_states_per_insn 0 total_states 0 peak_states 0 mark_read 1
";
        let parsed = parse_verifier_claims(log);
        assert!(!parsed.truncated_or_incomplete);
        assert!(parsed.warnings.is_empty(), "{:?}", parsed.warnings);
        let st = find_state(&parsed, 0, 0, ClaimPoint::From);
        assert_eq!(
            *reg(st, 1),
            ClaimValue::Pointer {
                kind: "fp".into(),
                offset: Some(ClaimRange {
                    smin: Some(-8),
                    smax: Some(-8),
                    ..Default::default()
                }),
                imm: Some(-8),
                extra: String::new()
            }
        );
        assert_eq!(
            *reg(st, 2),
            ClaimValue::Pointer {
                kind: "fp".into(),
                offset: Some(ClaimRange {
                    smin: Some(-16),
                    smax: Some(-16),
                    ..Default::default()
                }),
                imm: Some(-16),
                extra: String::new()
            }
        );
        assert_eq!(*reg(st, 3), ClaimValue::Scalar(ClaimRange::default()));
        assert_eq!(*reg(st, 4), ClaimValue::Constant((-2147483648i64) as u64));
        assert_eq!(
            *reg(st, 5),
            ClaimValue::Scalar(ClaimRange {
                smin: Some(-2),
                smax: Some(0x7fff),
                umin: Some(1),
                umax: Some(u64::MAX),
                smin32: Some(-2),
                smax32: Some(-32768),
                umin32: None,
                umax32: None,
                tnum: None,
            })
        );
        assert_eq!(
            *reg(st, 6),
            ClaimValue::Pointer {
                kind: "ctx".into(),
                offset: None,
                imm: None,
                extra: String::new()
            }
        );
        assert!(matches!(reg(st, 7), ClaimValue::Pointer { kind, .. } if kind == "map_ptr"));
        assert!(matches!(reg(st, 8), ClaimValue::Pointer { kind, .. } if kind == "pkt"));
        assert!(matches!(reg(st, 9), ClaimValue::Pointer { kind, .. } if kind == "dynptr_ptr"));
    }

    #[test]
    fn parse_claims_truncated_incomplete_and_malformed() {
        // no summary line -> fail closed
        let no_summary = parse_verifier_claims("from -1 to 0: R10=fp0\n");
        assert!(no_summary.truncated_or_incomplete);

        // obvious mid-log start (pc 3 with no pc 0 entry)
        let mid = parse_verifier_claims(
            "3: R1=ctx()\nprocessed 1 insns (limit 1000000) max_states_per_insn 0\n",
        );
        assert!(mid.truncated_or_incomplete);

        // pc 0 entry with summary is complete
        let good = parse_verifier_claims("0: R1=ctx()\nprocessed 1 insns (limit 1000000)\n");
        assert!(!good.truncated_or_incomplete);

        // arbitrary/malformed input never panics; malformed claims warn and
        // become Unparsed
        let junk =
            "from to : R1=scalar(smin=\n::\n0: R2=scalar(smin=zzz) R3=what(\nprocessed 1 insns\n";
        let parsed = parse_verifier_claims(junk);
        assert!(!parsed.warnings.is_empty());
        let st = find_state(&parsed, 0, 0, ClaimPoint::Pre);
        assert!(matches!(*reg(st, 2), ClaimValue::Unparsed(_)));
        assert!(matches!(*reg(st, 3), ClaimValue::Unparsed(_)));
        let _ = parse_verifier_claims("( \u{0} ; ; R= = =");
    }

    #[test]
    fn parse_claims_var_off_without_ranges() {
        let log = "\
0: (61) r2 = *(u32 *)(r10 -4) ; R2=scalar(var_off=(0x10; 0xff)) R10=fp0
processed 1 insns
";
        let parsed = parse_verifier_claims(log);
        assert!(parsed.warnings.is_empty(), "{:?}", parsed.warnings);
        let post = find_state(&parsed, 0, 0, ClaimPoint::Post);
        assert_eq!(
            *reg(post, 2),
            ClaimValue::Scalar(ClaimRange {
                tnum: Some(ClaimTnum {
                    value: 0x10,
                    mask: 0xff
                }),
                ..Default::default()
            })
        );
    }
}
