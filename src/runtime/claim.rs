// ── Verifier-log claim oracle (P0-2) ──────────────────────────────────────
//!
//! Compares the register/pointer claims the kernel verifier wrote into a
//! level-2 log against the values actually observed during a deterministic
//! runtime execution. A mismatch is reported only when an observed value is
//! outside every comparable claim for the same `(pc, frame, reg)` (the
//! union-of-claims rule), which tolerates multiple verifier branch states.

use std::collections::{BTreeMap, BTreeSet};

use super::{GapClass, RegObservation, RootCause, TraceSummary};
use crate::insn::BpfInsn;
use crate::klog::{ClaimPoint, ClaimRange, ClaimValue, ParsedClaims, RegClaim, StateClaim};

/// Why a runtime observation violates the parsed verifier claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ClaimMismatchKind {
    Constant,
    SignedRange,
    UnsignedRange,
    Tnum,
    PointerOffset,
    PointerType,
}

impl ClaimMismatchKind {
    pub fn name(self) -> &'static str {
        match self {
            ClaimMismatchKind::Constant => "constant",
            ClaimMismatchKind::SignedRange => "signed-range",
            ClaimMismatchKind::UnsignedRange => "unsigned-range",
            ClaimMismatchKind::Tnum => "tnum",
            ClaimMismatchKind::PointerOffset => "pointer-offset",
            ClaimMismatchKind::PointerType => "pointer-type",
        }
    }
}

/// One observed verifier-claim mismatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClaimViolation {
    pub pc: u32,
    pub reg: u8,
    pub frame: u8,
    pub kind: ClaimMismatchKind,
    pub claimed: ClaimValue,
    pub actual: RegObservation,
    pub source: ClaimPoint,
    pub speculative: bool,
    pub source_line: usize,
    pub detail: String,
    pub class: GapClass,
}

impl ClaimViolation {
    pub fn root_cause(&self) -> RootCause {
        RootCause::RangePrecision
    }
}

/// Aggregate result of checking claims against one trace.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClaimCheckResult {
    pub checked_pc_regs: usize,
    pub violations: Vec<ClaimViolation>,
    pub skipped_pcs: usize,
    pub skipped_regs: usize,
}

impl ClaimCheckResult {
    pub fn is_empty(&self) -> bool {
        self.violations.is_empty()
    }

    pub fn first_violation(&self) -> Option<&ClaimViolation> {
        self.violations.first()
    }
}

/// Check `bits` against a parsed range/tnum claim.
///
/// Returns `Err(kind)` naming the first constraint that excludes the value.
fn claim_range_contains(
    bits: u64,
    range: &ClaimRange,
    check_32: bool,
) -> Result<(), ClaimMismatchKind> {
    let signed = bits as i64;
    if let Some(v) = range.smin
        && signed < v
    {
        return Err(ClaimMismatchKind::SignedRange);
    }
    if let Some(v) = range.smax
        && signed > v
    {
        return Err(ClaimMismatchKind::SignedRange);
    }
    if let Some(v) = range.umin
        && bits < v
    {
        return Err(ClaimMismatchKind::UnsignedRange);
    }
    if let Some(v) = range.umax
        && bits > v
    {
        return Err(ClaimMismatchKind::UnsignedRange);
    }
    if check_32 {
        let u32bits = bits as u32;
        let s32bits = u32bits as i32;
        if let Some(v) = range.smin32
            && s32bits < v
        {
            return Err(ClaimMismatchKind::SignedRange);
        }
        if let Some(v) = range.smax32
            && s32bits > v
        {
            return Err(ClaimMismatchKind::SignedRange);
        }
        if let Some(v) = range.umin32
            && u32bits < v
        {
            return Err(ClaimMismatchKind::UnsignedRange);
        }
        if let Some(v) = range.umax32
            && u32bits > v
        {
            return Err(ClaimMismatchKind::UnsignedRange);
        }
    }
    if let Some(tnum) = range.tnum
        && (bits & !tnum.mask) != (tnum.value & !tnum.mask)
    {
        return Err(ClaimMismatchKind::Tnum);
    }
    Ok(())
}

fn canonical_claim_base(kind: &str) -> Option<&'static str> {
    match kind {
        "fp" | "stack" => Some("fp"),
        "ctx" => Some("ctx"),
        "map_value" => Some("map_value"),
        "map_ptr" => Some("map_ptr"),
        "pkt" | "pkt_meta" | "pkt_end" => Some("pkt"),
        "ringbuf" | "ringbuf_mem" => Some("ringbuf"),
        "dynptr" | "dynptr_ptr" => Some("dynptr"),
        "mem" => Some("mem"),
        _ => None,
    }
}

/// Normalize a verifier pointer type string to the runtime kind family.
fn canonical_claim_kind(kind: &str) -> Option<&'static str> {
    let mut k = kind.trim();
    if let Some(rest) = k
        .strip_suffix("_or_null")
        .or_else(|| k.strip_suffix("or_null"))
    {
        k = rest;
    }
    if let Some(c) = canonical_claim_base(k) {
        return Some(c);
    }
    for prefix in [
        "rdonly_",
        "ringbuf_",
        "user_",
        "percpu_",
        "rcu_",
        "untrusted_",
        "trusted_",
    ] {
        if let Some(rest) = k.strip_prefix(prefix) {
            let rest = rest
                .strip_suffix("_or_null")
                .or_else(|| rest.strip_suffix("or_null"))
                .unwrap_or(rest);
            if let Some(c) = canonical_claim_base(rest) {
                return Some(c);
            }
        }
    }
    None
}

/// Normalize the runtime pointer kind recorded by the executor.
fn canonical_obs_kind(kind: &str) -> Option<&'static str> {
    match kind {
        "fp" | "stack" => Some("fp"),
        "ctx" => Some("ctx"),
        "map_object" | "map_ptr" => Some("map_ptr"),
        "map_value" => Some("map_value"),
        "pkt" | "packet" => Some("pkt"),
        "ringbuf" => Some("ringbuf"),
        "dynptr" | "dynptr_ptr" => Some("dynptr"),
        "mem" => Some("mem"),
        _ => None,
    }
}

fn pointer_offset_fits(
    range: &Option<ClaimRange>,
    imm: Option<i64>,
    actual: i64,
    family: &str,
) -> bool {
    // Packet/data_end and ringbuf helper pointers carry region-specific
    // offsets; map object pointers are not offset-arithmetic pointers. Skip
    // the offset comparison for those families and only check type identity.
    if matches!(family, "pkt" | "ringbuf" | "map_ptr") {
        return true;
    }
    if let Some(v) = imm
        && actual != v
    {
        return false;
    }
    if let Some(r) = range
        && claim_range_contains(actual as u64, r, false).is_err()
    {
        return false;
    }
    true
}

fn scalar_detail(value: u64, kind: ClaimMismatchKind) -> String {
    match kind {
        ClaimMismatchKind::Constant => {
            format!("runtime scalar {value} (0x{value:x}) does not equal claimed constant")
        }
        ClaimMismatchKind::SignedRange => format!(
            "runtime scalar {value} (signed {}) outside claimed signed range",
            value as i64
        ),
        ClaimMismatchKind::UnsignedRange => {
            format!("runtime scalar {value} (0x{value:x}) outside claimed unsigned range")
        }
        ClaimMismatchKind::Tnum => {
            format!("runtime scalar 0x{value:x} violates claimed var_off tnum")
        }
        ClaimMismatchKind::PointerOffset | ClaimMismatchKind::PointerType => {
            format!("runtime scalar {value} violates pointer claim")
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn make_violation(
    pc: u32,
    reg: u8,
    kind: ClaimMismatchKind,
    claimed: &ClaimValue,
    actual: RegObservation,
    state: &StateClaim,
    rc: &RegClaim,
    detail: String,
) -> ClaimViolation {
    let class = match kind {
        ClaimMismatchKind::PointerType => GapClass::G3,
        _ => GapClass::G7,
    };
    ClaimViolation {
        pc,
        reg,
        frame: state.frame,
        kind,
        claimed: claimed.clone(),
        actual,
        source: state.point,
        speculative: state.speculative,
        source_line: rc.source_line,
        detail,
        class,
    }
}

/// Check parsed verifier claims against observed runtime register values.
///
/// Truncated/incomplete logs are skipped (empty result). Unparsed,
/// uncomparable, and poison observations are skipped rather than reported.
pub fn check_claims(claims: &ParsedClaims, trace: &TraceSummary) -> ClaimCheckResult {
    check_claims_for_program(claims, trace, None)
}

/// Like [`check_claims`], but with the decoded program available.
///
/// The program resolves one ambiguity a bare trace cannot: a conditional
/// branch with `offset == 0` has both successors at `pc + 1`, so the
/// post-state the kernel printed on that line is one branch's refinement
/// and the trace cannot tell which path ran. Such post-states are skipped
/// instead of being attributed to the successor.
pub fn check_claims_for_program(
    claims: &ParsedClaims,
    trace: &TraceSummary,
    insns: Option<&[BpfInsn]>,
) -> ClaimCheckResult {
    let mut result = ClaimCheckResult::default();
    if claims.truncated_or_incomplete || trace.register_values.is_empty() {
        return result;
    }

    // A post-state (`; ...`) after pc P is a fall-through refinement for
    // P+1 when P branches, or the next sequential state for straight-line
    // code. It is only safe to attach it to P+1 when the observed path from
    // P goes solely to P+1 (no taken branch was observed): otherwise the
    // post-state belongs to a path this concrete execution did not take.
    let mut outgoing: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    for (from, to) in &trace.edges {
        outgoing.entry(*from).or_default().insert(*to);
    }

    // A `goto pc+0` branch takes and falls through to the same successor,
    // so the edge set cannot distinguish the refined branch from the other
    // one. Its post-state is not attributable to the observed path.
    let ambiguous_post = |pc: u32| {
        insns
            .and_then(|insns| insns.get(pc as usize))
            .is_some_and(|insn| insn.is_conditional_branch() && insn.branch_offset() == 0)
    };

    // Claims keyed by pc -> reg -> all claim sources (union-of-claims).
    type ClaimRef<'a> = (&'a RegClaim, &'a StateClaim);
    let mut by_pc: BTreeMap<u32, BTreeMap<u8, Vec<ClaimRef<'_>>>> = BTreeMap::new();
    for state in &claims.states {
        // Runtime traces are recorded for the main frame only.
        if state.frame != 0 {
            continue;
        }
        let targets: Vec<u32> = if state.point == ClaimPoint::Post {
            let next = state.pc.saturating_add(1);
            let follows_fallthrough = outgoing
                .get(&state.pc)
                .is_some_and(|targets| targets.len() == 1 && targets.contains(&next));
            if follows_fallthrough && !ambiguous_post(state.pc) {
                vec![next]
            } else {
                Vec::new()
            }
        } else {
            vec![state.pc]
        };
        if targets.is_empty() {
            continue;
        }
        for rc in &state.regs {
            if matches!(rc.value, ClaimValue::Unparsed(_)) {
                continue;
            }
            for target in &targets {
                by_pc
                    .entry(*target)
                    .or_default()
                    .entry(rc.reg)
                    .or_default()
                    .push((rc, state));
            }
        }
    }

    let mut trace_by_pc: BTreeMap<u32, BTreeMap<u8, &BTreeSet<RegObservation>>> = BTreeMap::new();
    for ((pc, reg), observations) in &trace.register_values {
        trace_by_pc
            .entry(*pc)
            .or_default()
            .insert(*reg, observations);
    }

    for (pc, regs) in trace_by_pc {
        let Some(pc_claims) = by_pc.get(&pc) else {
            result.skipped_pcs += 1;
            continue;
        };
        for (reg, observations) in regs {
            let Some(candidates) = pc_claims.get(&reg) else {
                result.skipped_regs += 1;
                continue;
            };
            let mut any_comparable = false;
            for obs in observations {
                match obs {
                    RegObservation::Poison => continue,
                    RegObservation::Scalar(value) => {
                        let mut comparable = 0usize;
                        let mut matched = false;
                        let mut first_fail: Option<(&RegClaim, &StateClaim, ClaimMismatchKind)> =
                            None;
                        for (rc, st) in candidates {
                            match &rc.value {
                                ClaimValue::Constant(c) => {
                                    comparable += 1;
                                    if c == value {
                                        matched = true;
                                        break;
                                    }
                                    if first_fail.is_none() {
                                        first_fail = Some((rc, st, ClaimMismatchKind::Constant));
                                    }
                                }
                                ClaimValue::Scalar(range) => {
                                    comparable += 1;
                                    match claim_range_contains(*value, range, true) {
                                        Ok(()) => {
                                            matched = true;
                                            break;
                                        }
                                        Err(kind) => {
                                            if first_fail.is_none() {
                                                first_fail = Some((rc, st, kind));
                                            }
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                        if comparable == 0 {
                            continue;
                        }
                        any_comparable = true;
                        if matched {
                            continue;
                        }
                        if let Some((rc, st, kind)) = first_fail {
                            result.violations.push(make_violation(
                                pc,
                                reg,
                                kind,
                                &rc.value,
                                RegObservation::Scalar(*value),
                                st,
                                rc,
                                scalar_detail(*value, kind),
                            ));
                        }
                    }
                    RegObservation::Ptr { kind, offset } => {
                        let Some(obs_kind) = canonical_obs_kind(kind) else {
                            continue;
                        };
                        let mut comparable = false;
                        let mut matched = false;
                        let mut first_offset_fail: Option<(&RegClaim, &StateClaim)> = None;
                        let mut first_type_fail: Option<(&RegClaim, &StateClaim)> = None;
                        for (rc, st) in candidates {
                            let ClaimValue::Pointer {
                                kind: claim_kind,
                                offset: claim_range,
                                imm,
                                ..
                            } = &rc.value
                            else {
                                continue;
                            };
                            let Some(claim_family) = canonical_claim_kind(claim_kind) else {
                                continue;
                            };
                            comparable = true;
                            if claim_family != obs_kind {
                                if first_type_fail.is_none() {
                                    first_type_fail = Some((rc, st));
                                }
                                continue;
                            }
                            if pointer_offset_fits(claim_range, *imm, *offset, claim_family) {
                                matched = true;
                                break;
                            }
                            if first_offset_fail.is_none() {
                                first_offset_fail = Some((rc, st));
                            }
                        }
                        if !comparable {
                            continue;
                        }
                        any_comparable = true;
                        if matched {
                            continue;
                        }
                        if let Some((rc, st)) = first_offset_fail {
                            let actual = RegObservation::Ptr {
                                kind: kind.clone(),
                                offset: *offset,
                            };
                            let detail = format!(
                                "runtime pointer {kind} offset {offset} outside claimed pointer offset"
                            );
                            result.violations.push(make_violation(
                                pc,
                                reg,
                                ClaimMismatchKind::PointerOffset,
                                &rc.value,
                                actual,
                                st,
                                rc,
                                detail,
                            ));
                        } else if let Some((rc, st)) = first_type_fail {
                            let actual = RegObservation::Ptr {
                                kind: kind.clone(),
                                offset: *offset,
                            };
                            let detail = format!(
                                "runtime pointer kind {kind} incompatible with claimed pointer kind"
                            );
                            result.violations.push(make_violation(
                                pc,
                                reg,
                                ClaimMismatchKind::PointerType,
                                &rc.value,
                                actual,
                                st,
                                rc,
                                detail,
                            ));
                        }
                    }
                }
            }
            if any_comparable {
                result.checked_pc_regs += 1;
            } else {
                result.skipped_regs += 1;
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::klog::parse_verifier_claims;

    fn summary_log(from_state: &str) -> String {
        format!("from -1 to 0: {from_state}\n0: (95) exit\nprocessed 1 insns (limit 1000000)\n")
    }

    fn trace_with(pc: u32, reg: u8, obs: RegObservation) -> TraceSummary {
        let mut trace = TraceSummary::default();
        let mut set = BTreeSet::new();
        set.insert(obs);
        trace.register_values.insert((pc, reg), set);
        trace
    }

    #[test]
    fn known_good_no_violation() {
        let log = summary_log("R0=scalar(smin=0,smax=10,umin=0,umax=10) R1=fp-8 R2=7 R10=fp0");
        let claims = parse_verifier_claims(&log);
        assert!(!claims.truncated_or_incomplete);
        let mut trace = TraceSummary::default();
        let scalar_set = BTreeSet::from([RegObservation::Scalar(5), RegObservation::Scalar(10)]);
        trace.register_values.insert((0, 0), scalar_set);
        trace.register_values.insert(
            (0, 1),
            BTreeSet::from([RegObservation::Ptr {
                kind: "fp".into(),
                offset: -8,
            }]),
        );
        trace
            .register_values
            .insert((0, 2), BTreeSet::from([RegObservation::Scalar(7)]));
        trace.register_values.insert(
            (0, 10),
            BTreeSet::from([RegObservation::Ptr {
                kind: "fp".into(),
                offset: 0,
            }]),
        );
        let res = check_claims(&claims, &trace);
        assert!(res.is_empty(), "{:?}", res.violations);
        assert_eq!(res.checked_pc_regs, 4);
    }

    #[test]
    fn synthetic_signed_unsigned_tnum_mismatch() {
        let log = summary_log(
            "R0=scalar(smin=0,smax=5) R1=scalar(umin=0,umax=5) R2=scalar(var_off=(0x0; 0xff)) R10=fp0",
        );
        let claims = parse_verifier_claims(&log);
        let mut trace = TraceSummary::default();
        // signed mismatch: actual 10 outside smin 0..smax 5
        trace
            .register_values
            .insert((0, 0), BTreeSet::from([RegObservation::Scalar(10)]));
        // unsigned mismatch: actual bits 0xffff... outside umax 5
        trace
            .register_values
            .insert((0, 1), BTreeSet::from([RegObservation::Scalar(u64::MAX)]));
        // tnum mismatch: known bits above the mask must be 0, actual has bit 8
        trace
            .register_values
            .insert((0, 2), BTreeSet::from([RegObservation::Scalar(0x100)]));

        let res = check_claims(&claims, &trace);
        assert_eq!(res.violations.len(), 3, "{:?}", res.violations);
        let kinds: Vec<_> = res.violations.iter().map(|v| v.kind).collect();
        assert!(kinds.contains(&ClaimMismatchKind::SignedRange));
        assert!(kinds.contains(&ClaimMismatchKind::UnsignedRange));
        assert!(kinds.contains(&ClaimMismatchKind::Tnum));
        for v in &res.violations {
            assert_eq!(v.class, GapClass::G7);
            assert_eq!(v.pc, 0);
            assert_eq!(v.source, ClaimPoint::From);
        }
    }

    #[test]
    fn constant_mismatch() {
        let log = summary_log("R2=7 R10=fp0");
        let claims = parse_verifier_claims(&log);
        let trace = trace_with(0, 2, RegObservation::Scalar(8));
        let res = check_claims(&claims, &trace);
        assert_eq!(res.violations.len(), 1);
        let v = res.first_violation().unwrap();
        assert_eq!(v.kind, ClaimMismatchKind::Constant);
        assert_eq!(v.claimed, ClaimValue::Constant(7));
        assert_eq!(v.actual, RegObservation::Scalar(8));
        assert_eq!(v.class, GapClass::G7);
    }

    #[test]
    fn pointer_offset_and_type_mismatch() {
        let log = summary_log("R1=fp-8 R2=ctx() R10=fp0");
        let claims = parse_verifier_claims(&log);

        // offset mismatch: actual fp-16 vs claimed fp-8
        let trace = trace_with(
            0,
            1,
            RegObservation::Ptr {
                kind: "fp".into(),
                offset: -16,
            },
        );
        let res = check_claims(&claims, &trace);
        assert_eq!(res.violations.len(), 1);
        let v = res.first_violation().unwrap();
        assert_eq!(v.kind, ClaimMismatchKind::PointerOffset);
        assert_eq!(v.class, GapClass::G7);

        // type mismatch: actual fp vs claimed ctx (unambiguous kinds)
        let trace = trace_with(
            0,
            2,
            RegObservation::Ptr {
                kind: "fp".into(),
                offset: 0,
            },
        );
        let res = check_claims(&claims, &trace);
        assert_eq!(res.violations.len(), 1);
        let v = res.first_violation().unwrap();
        assert_eq!(v.kind, ClaimMismatchKind::PointerType);
        assert_eq!(v.class, GapClass::G3);
    }

    #[test]
    fn union_of_claims_tolerates_branch_states() {
        // two states for the same pc: one narrow (0..5), one covering 0..20;
        // an observed 10 must be accepted because one claim contains it.
        let log = "\
from -1 to 0: R0=scalar(smin=0,smax=5) R10=fp0
from -1 to 0: R0=scalar(smin=0,smax=20) R10=fp0
0: (95) exit
processed 1 insns (limit 1000000)
";
        let claims = parse_verifier_claims(log);
        let res = check_claims(&claims, &trace_with(0, 0, RegObservation::Scalar(10)));
        assert!(res.is_empty(), "{:?}", res.violations);
        // 25 is outside both claims -> mismatch
        let res = check_claims(&claims, &trace_with(0, 0, RegObservation::Scalar(25)));
        assert_eq!(res.violations.len(), 1);
    }

    #[test]
    fn truncated_log_is_skipped() {
        // no summary -> truncated_or_incomplete
        let log = "from -1 to 0: R2=7 R10=fp0\n0: (95) exit\n";
        let claims = parse_verifier_claims(log);
        assert!(claims.truncated_or_incomplete);
        let res = check_claims(&claims, &trace_with(0, 2, RegObservation::Scalar(8)));
        assert!(res.is_empty());
        assert_eq!(res.checked_pc_regs, 0);
    }

    #[test]
    fn poison_and_unparsed_are_skipped() {
        let log = summary_log("R0=scalar(smin=0,smax=5) R1=scalar(smin=bad) R10=fp0");
        let claims = parse_verifier_claims(&log);
        let mut trace = TraceSummary::default();
        trace
            .register_values
            .insert((0, 0), BTreeSet::from([RegObservation::Poison]));
        trace
            .register_values
            .insert((0, 1), BTreeSet::from([RegObservation::Scalar(1000)]));
        let res = check_claims(&claims, &trace);
        assert!(res.is_empty(), "{:?}", res.violations);
        assert_eq!(res.checked_pc_regs, 0);
        assert_eq!(res.skipped_regs, 2);
    }

    #[test]
    fn unknown_pc_is_skipped() {
        let log = summary_log("R0=7 R10=fp0");
        let claims = parse_verifier_claims(&log);
        let res = check_claims(&claims, &trace_with(99, 0, RegObservation::Scalar(8)));
        assert!(res.is_empty());
        assert_eq!(res.skipped_pcs, 1);
    }

    #[test]
    fn step_and_base_scalar_fields_do_not_poison_the_claim() {
        // bpf-next prints `step=BASE+STEP` for non-enumerated loop scalars
        // (kernel/bpf/log.c:695). It is a reachability hint, not a violated
        // constraint: the printed ranges are still a superset. Before this
        // was ignored the whole claim became Unparsed, which narrowed the
        // union-of-claims and reported a false `constant` mismatch against
        // the loop re-entry value.
        let log = "\
from -1 to 0: R3=0 R10=fp0
0: (b7) r3 = 0 ; R3=0
from 0 to 1: R3=scalar(smin=0,smax=2,var_off=(0x0; 0x2),step=0+2) R10=fp0
1: R3=scalar(smin=0,smax=2,var_off=(0x0; 0x2),step=0+2) R10=fp0
1: (07) r3 += 1 ; R3=scalar(smin=0,smax=3,var_off=(0x0; 0x3),step=0+2)
2: (95) exit
processed 3 insns (limit 1000000)
";
        let claims = parse_verifier_claims(log);
        assert!(
            !claims.warnings.iter().any(|w| w.contains("step")),
            "step= must not warn: {:?}",
            claims.warnings
        );
        let mut trace = TraceSummary::default();
        trace.edges.insert((0, 1));
        trace.edges.insert((1, 2));
        trace
            .register_values
            .insert((1, 3), BTreeSet::from([RegObservation::Scalar(2)]));
        let res = check_claims(&claims, &trace);
        assert!(res.is_empty(), "{:?}", res.violations);
        // The `step=` claims are what cover the observed value: dropping them
        // (the pre-fix Unparsed behaviour) leaves only the stale R3=0 claim.
        let mut poisoned = claims.clone();
        for state in &mut poisoned.states {
            for rc in &mut state.regs {
                if matches!(rc.value, ClaimValue::Scalar(_)) {
                    rc.value = ClaimValue::Unparsed(rc.raw.clone());
                }
            }
        }
        assert!(!check_claims(&poisoned, &trace).violations.is_empty());
    }

    #[test]
    fn zero_offset_branch_post_state_is_not_attributed_to_successor() {
        // `goto pc+0` has both successors at pc+1, so the post-state the
        // kernel printed on that line refines only one of the two branches
        // and the trace cannot say which path ran. Attributing it to the
        // successor produced false `constant` mismatches (a pruned branch's
        // refinement compared against the observed other branch).
        let log = "\
from -1 to 0: R0=0 R7=0 R10=fp0
0: (b7) r0 = 0 ; R0=0
1: (b4) w7 = 0 ; R7=0
2: (5d) if r0 != r7 goto pc+0 ; R0=0 R7=0
3: (b7) r0 = 1 ; R0=1
4: (95) exit
processed 5 insns (limit 1000000)
";
        let insns = crate::insn::decode_program(&[
            0xb7, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // r0 = 0
            0xb4, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // w7 = 0
            0x5d, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // if r0 != r7 goto +0
            0xb7, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, // r0 = 1
            0x95, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // exit
        ])
        .expect("decode");
        let claims = parse_verifier_claims(log);
        let mut trace = TraceSummary::default();
        trace.edges.insert((0, 1));
        trace.edges.insert((1, 2));
        trace.edges.insert((2, 3));
        trace.edges.insert((3, 4));
        // The runtime took the fall-through with R0 = a non-zero scalar, so
        // the kernel's `R0=0` post-state on the branch line must be skipped.
        trace
            .register_values
            .insert((3, 0), BTreeSet::from([RegObservation::Scalar(7)]));
        let res = check_claims_for_program(&claims, &trace, Some(&insns));
        assert!(res.is_empty(), "{:?}", res.violations);
        // Without the program the ambiguity is invisible: this documents why
        // the program-aware entry point exists.
        let unguarded = check_claims(&claims, &trace);
        assert!(!unguarded.violations.is_empty());
    }

    #[test]
    fn post_state_applies_to_successor_pre_state() {
        // At pc 2 the runtime pre-state has R9=1; the `; R9=0` post-state
        // belongs to the successor pc 3 and must not be compared against
        // pc 2's pre-state.
        let log = "\
from -1 to 0: R10=fp0
0: (b7) r9 = 1 ; R9=1
1: (ac) w9 ^= w9 ; R9=0
2: (07) r9 += 1 ; R9=1
3: (95) exit
processed 4 insns (limit 1000000)
";
        let claims = parse_verifier_claims(log);
        let mut trace = TraceSummary::default();
        trace.edges.insert((0, 1));
        trace.edges.insert((1, 2));
        trace.edges.insert((2, 3));
        trace
            .register_values
            .insert((2, 9), BTreeSet::from([RegObservation::Scalar(0)]));
        trace
            .register_values
            .insert((3, 9), BTreeSet::from([RegObservation::Scalar(1)]));
        let res = check_claims(&claims, &trace);
        assert!(res.is_empty(), "{:?}", res.violations);
    }

    #[test]
    fn speculative_claim_preserves_provenance() {
        let log = "\
from -1 to 0: R0=7 R10=fp0
from 1 to 0 (speculative execution): R0=8 R10=fp0
0: (95) exit
processed 1 insns (limit 1000000)
";
        let claims = parse_verifier_claims(log);
        assert!(claims.states.iter().any(|s| s.speculative));
        // 8 matches the speculative state, so union-of-claims tolerates it.
        let res = check_claims(&claims, &trace_with(0, 0, RegObservation::Scalar(8)));
        assert!(res.is_empty(), "{:?}", res.violations);
        // 9 matches neither -> violation attributed to the first (non-spec)
        // claim in parse order.
        let res = check_claims(&claims, &trace_with(0, 0, RegObservation::Scalar(9)));
        assert_eq!(res.violations.len(), 1);
        assert!(!res.violations[0].speculative);
    }
}
