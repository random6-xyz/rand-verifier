// ── Fuzzer oracle: mini + concrete + kernel classification (v0.7, #68) ──────

//! Turns one program's three verdict sources into exactly one bucket of
//! the classification matrix (FUZZ_PLAN §3). Concrete is the witness
//! axis: a concrete failure is a genuine unsafe witness, while a clean
//! concrete run is bounded evidence — the exploration covers one seed
//! per value set and a budget per path, so `Safe` means "no unsafe
//! witness found", not a proof of safety (the candidate buckets are
//! named "candidate" for this reason). Mini additionally finds
//! rand-verifier's own bugs; the kernel side (when available) finds
//! kernel precision/soundness candidates.
//! The v0.6 diff whitelist is reused, never forked.

use crate::concrete::{ConcreteFailure, ConcreteReport, ConcreteVerdict};
use crate::diff::{SideVerdict, whitelisted};
use crate::env::BpfVerifierEnv;
use crate::klog::ReasonCategory;
use crate::runtime::{RuntimeOutcome, RuntimeStatus};
use crate::spec::{SpecVerdict, verify_spec_with_cpus};

/// The spec side of one program — the fourth verdict axis (issue
/// #113): the independent safety spec (src/spec) either accepts,
/// rejects, or cannot judge (the program uses a surface the spec does
/// not model).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecSide {
    /// The spec found no safety violation.
    Accept,
    /// The spec found a safety violation.
    Reject,
    /// The spec could not produce a verdict (unknown helper,
    /// unsupported surface) — a non-finding.
    Inconclusive,
}

/// Map the spec runner's verdict onto the oracle axis.
pub fn spec_side(verdict: &SpecVerdict) -> SpecSide {
    match verdict {
        SpecVerdict::Accept => SpecSide::Accept,
        SpecVerdict::Reject(_) => SpecSide::Reject,
        SpecVerdict::Inconclusive => SpecSide::Inconclusive,
    }
}

/// Why the models could not judge a program (#131): the instruction or
/// surrounding surface is simply not modelled yet. A surface gap is not a
/// finding — counting it as one is what made the 2026-10 campaign look like
/// 391 findings when 179 of the disagreements were "the model cannot parse
/// this".
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SurfaceGapKind {
    /// A kernel instruction this verifier does not decode yet
    /// ("unsupported instruction 0xdb: ...").
    DecodeUnsupported,
    /// A pseudo map fd that was not registered at load time
    /// ("unknown map fd N").
    UnknownMapFd,
    /// A helper the mini/concrete side does not implement.
    UnknownHelper,
    /// A kfunc without BTF support.
    UnknownKfunc,
    /// Context access for a program type without a modelled ctx layout.
    UnmodeledCtx,
    /// A program type the loader/models do not represent.
    UnmodeledProgType,
    /// Any other "model cannot judge this" reason.
    Other,
}

impl SurfaceGapKind {
    pub fn name(&self) -> &'static str {
        match self {
            SurfaceGapKind::DecodeUnsupported => "decode-unsupported",
            SurfaceGapKind::UnknownMapFd => "unknown-map-fd",
            SurfaceGapKind::UnknownHelper => "unknown-helper",
            SurfaceGapKind::UnknownKfunc => "unknown-kfunc",
            SurfaceGapKind::UnmodeledCtx => "unmodeled-ctx",
            SurfaceGapKind::UnmodeledProgType => "unmodeled-prog-type",
            SurfaceGapKind::Other => "other",
        }
    }
}

/// Classify a "the model does not support this" message. The messages are
/// the ones decode/exec/spec already produce, so the oracle does not need
/// a second taxonomy.
pub fn surface_gap_kind(message: &str) -> Option<SurfaceGapKind> {
    if message.contains("unsupported instruction") {
        return Some(SurfaceGapKind::DecodeUnsupported);
    }
    if message.contains("unknown map fd") {
        return Some(SurfaceGapKind::UnknownMapFd);
    }
    if message.contains("unknown kfunc") || message.contains("not a vmlinux function") {
        return Some(SurfaceGapKind::UnknownKfunc);
    }
    if message.contains("unknown helper") {
        return Some(SurfaceGapKind::UnknownHelper);
    }
    // Only an unmodelled context field/pointer is a gap: an `invalid
    // bpf_context access` is a real verdict (the kernel's
    // is_valid_access rejects the same access).
    if message.contains("ctx load") || message.contains("ctx store") {
        return Some(SurfaceGapKind::UnmodeledCtx);
    }
    if message.contains("not supported") {
        return Some(SurfaceGapKind::Other);
    }
    None
}

/// The concrete side of one program — the oracle's witness axis (a
/// concrete failure is a real unsafe witness; a clean run is bounded
/// evidence, not a proof).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConcreteSide {
    /// The concrete run found no unsafe witness (bounded exploration —
    /// evidence of safety, not a proof).
    Safe,
    /// The concrete run failed, or the abstract states failed to cover
    /// it (accepted programs).
    Unsafe,
    /// The concrete run hit an exploration budget — non-finding.
    Inconclusive,
}

/// Read the concrete side from a verification report.
pub(crate) fn concrete_side(report: &ConcreteReport) -> ConcreteSide {
    match report.verdict {
        ConcreteVerdict::Safe => ConcreteSide::Safe,
        ConcreteVerdict::Unsafe => ConcreteSide::Unsafe,
        ConcreteVerdict::Inconclusive => ConcreteSide::Inconclusive,
    }
}

/// The runtime-safety axis (plan §1/§5): the sanitizing executor either
/// observed a violation, ran clean within its search budget, or could not
/// judge the program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeSide {
    /// No violation found within the input search budget (bounded evidence).
    Safe,
    /// A concrete input triggered an invariant violation.
    Violation,
    /// The runtime model does not cover a surface the program uses.
    Unsupported,
    /// The search budget was exhausted before a verdict.
    Inconclusive,
}

/// Map a runtime outcome onto the oracle axis.
pub fn runtime_side(outcome: &RuntimeOutcome) -> RuntimeSide {
    match &outcome.status {
        RuntimeStatus::Clean => RuntimeSide::Safe,
        RuntimeStatus::Violation(_) => RuntimeSide::Violation,
        RuntimeStatus::Unsupported { .. } => RuntimeSide::Unsupported,
        RuntimeStatus::BudgetExceeded => RuntimeSide::Inconclusive,
    }
}

/// Fold the runtime axis into an existing classification: a kernel-ACCEPT
/// program with a runtime violation is the strongest verifier↔execution
/// GAP finding. A kernel-REJECT program with a violation is not a gap
/// (the verifier did its job); a skipped kernel column stays model-only
/// (never promoted to a soundness finding).
pub fn classify_with_runtime(
    base: Finding,
    kernel: &SideVerdict,
    outcome: &RuntimeOutcome,
) -> Finding {
    match (runtime_side(outcome), kernel) {
        (RuntimeSide::Violation, SideVerdict::Accept) => Finding::VerifierRuntimeGap,
        _ => base,
    }
}

/// The P2-2 finding status model: the triage state of one finding across
/// the kernel column, the runtime axis and the claim oracle. Exactly one
/// status per finding; `name()` strings are the artifact contract
/// consumed by the funnel summaries (`by_status`), the gap_mine manifest
/// rows, the finding `meta.json`/report fields and
/// `tools/validate_gap_funnel.py` (which cross-checks the counters).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FindingStatus {
    /// Kernel REJECT under `BPF_F_TEST_REG_INVARIANTS` whose message marks
    /// an internal verifier invariant failure — a verifier-bug candidate
    /// (P0-3 triage), not a precision gap.
    KernelInvariantFail,
    /// Kernel ACCEPT + runtime-safety violation — the strongest
    /// verifier↔execution soundness GAP state.
    KernelAcceptRuntimeViolation,
    /// Kernel ACCEPT + verifier-claim mismatch (without a runtime
    /// violation) — a range/tnum inference error on an accepted program.
    KernelAcceptClaimMismatch,
    /// Kernel REJECT + runtime-safe baseline — an overstrict/precision
    /// candidate (the verifier rejected a program whose bounded runtime
    /// execution found no violation).
    KernelRejectRuntimeSafe,
    /// No kernel verdict (skipped column) + runtime violation — a
    /// model-only candidate pending kernel confirmation.
    ModelOnly,
}

impl FindingStatus {
    pub fn name(self) -> &'static str {
        match self {
            FindingStatus::KernelInvariantFail => "kernel-invariant-fail",
            FindingStatus::KernelAcceptRuntimeViolation => "kernel-accept+runtime-violation",
            FindingStatus::KernelAcceptClaimMismatch => "kernel-accept+claim-mismatch",
            FindingStatus::KernelRejectRuntimeSafe => "kernel-reject+runtime-safe",
            FindingStatus::ModelOnly => "model-only",
        }
    }
}

/// Whether a kernel rejection message marks a `BPF_F_TEST_REG_INVARIANTS`
/// internal-invariant failure. Same markers as
/// `tools/validate_flag_matrix.py` (`_is_invariant_message`): the literal
/// "reg invariants violation" / "verifier bug:" the kernel prints when the
/// test flag trips on an inconsistent verifier state.
pub fn is_kernel_invariant_fail_message(message: &str) -> bool {
    let lowered = message.to_ascii_lowercase();
    lowered.contains("reg invariants violation") || lowered.contains("verifier bug:")
}

/// Derive the P2-2 finding status of one evaluated program. Returns `None`
/// for non-finding outcomes: a kernel-ACCEPT program without a violation
/// or claim mismatch, a kernel-REJECT program the runtime axis also flags
/// (the verifier did its job), and a skipped column without a violation.
/// Precedence: an invariant-fail rejection outranks the overstrict status
/// (it names a verifier bug, not a precision gap).
pub fn finding_status(
    kernel: &SideVerdict,
    outcome: &RuntimeOutcome,
    claim_mismatch: bool,
    reg_invariants: bool,
    kernel_message: Option<&str>,
) -> Option<FindingStatus> {
    match kernel {
        SideVerdict::Accept => match &outcome.status {
            RuntimeStatus::Violation(_) => Some(FindingStatus::KernelAcceptRuntimeViolation),
            _ if claim_mismatch => Some(FindingStatus::KernelAcceptClaimMismatch),
            _ => None,
        },
        SideVerdict::Reject { .. } => {
            if reg_invariants && kernel_message.is_some_and(is_kernel_invariant_fail_message) {
                Some(FindingStatus::KernelInvariantFail)
            } else if matches!(outcome.status, RuntimeStatus::Clean) {
                Some(FindingStatus::KernelRejectRuntimeSafe)
            } else {
                None
            }
        }
        SideVerdict::Skipped => match &outcome.status {
            RuntimeStatus::Violation(_) => Some(FindingStatus::ModelOnly),
            _ => None,
        },
    }
}

/// The classification of one program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Finding {
    /// 🎯 Kernel REJECT + concrete SAFE (non-whitelisted) — the v0.7
    /// target: the kernel rejects a program the bounded concrete run
    /// found no unsafe witness for. A candidate: `concrete SAFE` is
    /// evidence, not a proof of safety.
    PrecisionCandidate,
    /// 🚨 Kernel ACCEPT + spec REJECT (concrete SAFE) — the spec's
    /// independent safety judgment says the kernel accepted an unsafe
    /// program (#113): a soundness candidate backed by the spec, not
    /// by mini's model.
    KernelUnsoundCandidate,
    /// 🎯 Kernel REJECT + spec ACCEPT (concrete SAFE) — the spec
    /// judged the program safe while the kernel rejected it (#113): a
    /// precision candidate backed by the spec.
    KernelOverstrictCandidate,
    /// 🚨 Kernel ACCEPT + concrete UNSAFE — the v1.0 target: the kernel
    /// accepts a program with a genuine unsafe witness. Saved
    /// separately.
    SoundnessCandidate,
    /// 🚨 Kernel ACCEPT + runtime-safety violation (the sanitizing
    /// runtime axis): the verifier accepted a program whose actual
    /// execution violates a memory-safety/definedness invariant under a
    /// concrete input.
    VerifierRuntimeGap,
    /// mini REJECT + kernel ACCEPT (concrete SAFE) — rand-verifier is
    /// more conservative than the kernel (our side).
    RvPrecisionGap,
    /// mini ACCEPT + concrete UNSAFE — a rand-verifier model bug. Must
    /// surface loudly (report channel), never silently.
    RvSoundnessBug,
    /// The rand-verifier side (mini) panicked while verifying the
    /// program — a model crash, recorded as a finding instead of
    /// killing the whole campaign (the kernel verdict is still
    /// consulted).
    RvPanic,
    /// All sides agree — discard.
    Agree,
    /// A known design difference (diff whitelist, same-reason reject,
    /// strict-mode `!root` rules) — discard with a note.
    Whitelisted,
    /// The models do not cover this surface (unsupported instruction,
    /// unknown map fd/helper/kfunc, unmodelled ctx or prog type) — a
    /// non-finding (#131).
    SurfaceGap,
    /// Concrete inconclusive (loop budget) — non-finding.
    Inconclusive,
    /// The kernel side could not produce a verdict (privilege).
    Skipped,
}

impl Finding {
    pub fn name(&self) -> &'static str {
        match self {
            Finding::PrecisionCandidate => "precision-candidate",
            Finding::KernelUnsoundCandidate => "kernel-unsound-candidate",
            Finding::KernelOverstrictCandidate => "kernel-overstrict-candidate",
            Finding::SoundnessCandidate => "soundness-candidate",
            Finding::VerifierRuntimeGap => "verifier-runtime-gap",
            Finding::RvPrecisionGap => "rv-precision-gap",
            Finding::RvSoundnessBug => "rv-soundness-bug",
            Finding::RvPanic => "rv-panic",
            Finding::Agree => "agree",
            Finding::Whitelisted => "whitelisted",
            Finding::SurfaceGap => "surface-gap",
            Finding::Inconclusive => "inconclusive",
            Finding::Skipped => "skipped",
        }
    }

    /// Whether this classification is a stored finding (vs discarded).
    pub fn is_finding(&self) -> bool {
        matches!(
            self,
            Finding::PrecisionCandidate
                | Finding::KernelUnsoundCandidate
                | Finding::KernelOverstrictCandidate
                | Finding::SoundnessCandidate
                | Finding::VerifierRuntimeGap
                | Finding::RvPrecisionGap
                | Finding::RvSoundnessBug
                | Finding::RvPanic
        )
    }
}

/// The three verdict sources plus the context needed for whitelisting.
pub struct OracleInput<'a> {
    /// Program name (corpus fixture stem or a fuzzer-generated id) —
    /// used by the name-based diff whitelist.
    pub name: &'a str,
    /// The rand-verifier side (`diff::mini_side`).
    pub mini: &'a SideVerdict,
    /// The mini failure message, when mini rejected — needed to
    /// distinguish uninit-stack from uninit-register rejects (the
    /// category alone is too coarse; privileged loads allow uninit
    /// stack reads by design, #73 empirical).
    pub mini_reason: Option<&'a str>,
    /// The concrete side.
    pub concrete: ConcreteSide,
    /// The kernel side (`diff::kernel_side`), `Skipped` when the kernel
    /// was not consulted (unprivileged runs).
    pub kernel: &'a SideVerdict,
    /// The spec side (`spec_side` of `verify_spec`); `Inconclusive`
    /// when the program uses a surface the spec does not model (#113).
    pub spec: SpecSide,
    /// The kernel rejection message, when the kernel rejected — the
    /// strict-mode whitelist keys off the literal "for !root" suffix
    /// the kernel prints for unprivileged-only design rules (e.g.
    /// "R6 variable stack access prohibited for !root" is StackBounds
    /// category, but a `!root` rule like "R10 pointer comparison
    /// prohibited"; m5 empirical).
    pub kernel_reason: Option<&'a str>,
    /// Strict mode: the kernel ran with unprivileged-equivalent rules
    /// (v0.6 `--strict`), so `!root` rejections (R10 pointer comparison
    /// prohibited, insn limits) are design behaviour, not findings.
    pub strict: bool,
    /// The surface the models cannot judge, when there is one (#131).
    /// Takes precedence over every finding: "cannot parse" is never
    /// "the kernel is wrong".
    pub surface_gap: Option<SurfaceGapKind>,
}

/// Classify one program into exactly one [`Finding`]. The rules are
/// unambiguous (FUZZ_PLAN §3); precedence: model bugs > soundness >
/// precision > gaps > discard.
pub fn classify(input: &OracleInput) -> Finding {
    let OracleInput {
        name,
        mini,
        mini_reason,
        concrete,
        kernel,
        kernel_reason,
        strict,
        spec,
        surface_gap,
    } = input;
    // "the model cannot parse this" outranks every verdict: it is not
    // evidence about the kernel, so it must never reach a finding bucket
    // (#131).
    if surface_gap.is_some() {
        return Finding::SurfaceGap;
    }
    // the spec axis (issue #113) augments the three-axis matrix:
    // spec REJECT + kernel ACCEPT = kernel-unsound candidate, spec
    // ACCEPT + kernel REJECT = kernel-overstrict candidate. The spec
    // only judges programs inside its modeled surface; `Inconclusive`
    // keeps the classic three-axis rules untouched. Precedence stays
    // model bugs > soundness > precision (the concrete witness axis
    // outranks the spec's static judgment).
    if matches!(spec, SpecSide::Reject)
        && matches!(concrete, ConcreteSide::Safe)
        && matches!(kernel, SideVerdict::Accept)
    {
        // a kernel-accepts pair stays whitelisted when it is a known
        // design difference (privileged leniency etc.)
        if whitelisted(name, mini, kernel, *mini_reason).is_some()
            || crate::diff::privileged_stack_leniency(mini, *mini_reason)
        {
            return Finding::Whitelisted;
        }
        return Finding::KernelUnsoundCandidate;
    }
    match concrete {
        ConcreteSide::Inconclusive => Finding::Inconclusive,
        ConcreteSide::Unsafe => match mini {
            SideVerdict::Accept => Finding::RvSoundnessBug,
            SideVerdict::Reject { .. } => match kernel {
                // v0.6 kernel-accepts fixtures are design behaviour
                // (e.g. stack_write_before_read under privilege)
                SideVerdict::Accept => {
                    if whitelisted(name, mini, kernel, *mini_reason).is_some()
                        || crate::diff::privileged_stack_leniency(mini, *mini_reason)
                    {
                        Finding::Whitelisted
                    } else {
                        Finding::SoundnessCandidate
                    }
                }
                _ => Finding::Agree,
            },
            SideVerdict::Skipped => Finding::Agree,
        },
        ConcreteSide::Safe => match kernel {
            SideVerdict::Skipped => Finding::Skipped,
            SideVerdict::Accept => match mini {
                SideVerdict::Reject { .. } => {
                    // (the spec-Reject variant of this pair was
                    // already returned by the top branch above)
                    if whitelisted(name, mini, kernel, *mini_reason).is_some() {
                        Finding::Whitelisted
                    } else {
                        Finding::RvPrecisionGap
                    }
                }
                _ => Finding::Agree,
            },
            SideVerdict::Reject { category } => {
                // both sides reject — the kernel is not rejecting a
                // concretely safe program the way rand-verifier sees
                // it; different categories just mean the two verifiers
                // tripped on different rules first. Not a precision
                // candidate (that requires mini to accept).
                if matches!(mini, SideVerdict::Reject { .. }) {
                    return Finding::Whitelisted;
                }
                // strict mode: only explicitly marked unprivileged-only
                // kernel rules are design differences. A broad reason
                // category can also describe an ordinary precision gap.
                if *strict && kernel_reason.is_some_and(|m| m.contains("for !root")) {
                    return Finding::Whitelisted;
                }
                // both sides reject for the same reason — an intended
                // agreement, not a kernel precision candidate
                if let SideVerdict::Reject { category: mini_cat } = mini
                    && mini_cat == category
                {
                    return Finding::Whitelisted;
                }
                // unbounded-loop rejections: the concrete run's finite
                // execution does not prove the loop is bounded, so a
                // kernel loop rejection (back-edge / infinite loop) is
                // design behaviour even when mini's category differs
                // (e.g. the kernel log noise hides the reason in Other)
                if matches!(category, ReasonCategory::Loop)
                    && mini_reason.is_some_and(|m| m.contains("loop") || m.contains("back edge"))
                {
                    return Finding::Whitelisted;
                }
                // strict mode: the unprivileged stack-write rule
                // (check_stack_write_fixed_off without bpf_capable) does
                // NOT initialize the unwritten bytes of a partially
                // covered slot — a subsequent load of those bytes is
                // "invalid read from stack". mini models the privileged
                // rule (save_register_state marks the slot's remainder
                // MISC), so a mini ACCEPT here is the privileged-model
                // design difference, not a kernel precision gap
                // (mseed-202608161-12581: 4-byte store at -8, 4-byte
                // load at -4 — concretely safe, kernel rejects in
                // strict mode only).
                if *strict
                    && matches!(category, ReasonCategory::UninitRead)
                    && matches!(mini, SideVerdict::Accept)
                    && kernel_reason.is_some_and(|m| m.contains("invalid read from stack"))
                {
                    return Finding::Whitelisted;
                }
                // strict mode without CAP_PERFMON (bypass_spec_v1 =
                // false): the kernel sanitizes speculative paths and
                // explores statically-decided-dead branches with
                // unknown registers. On a bounded loop the dead back
                // edge makes the speculative path either re-reach the
                // branch with an EXACT-equal state ("infinite loop
                // detected", Loop) or walk ascending scalar bounds
                // until BPF_COMPLEXITY_LIMIT_INSNS ("BPF program is
                // too large. Processed ... insn", Complexity). Both
                // reject a program whose real paths terminate (mini
                // and concrete are clean; the privileged load accepts
                // it), so they are kernel-side false rejects and stay
                // precision/kernel-overstrict candidates. They are
                // deliberately NOT whitelisted: the same mechanism
                // also rejects the K-1b live false reject
                // (tools/WHITELIST.md, docs/loop-complexity-audit.md).
                // spec ACCEPT + kernel REJECT: the independent spec
                // judged the program safe — a kernel over-strictness
                // candidate (it outranks the classic precision
                // candidate, which rests on mini alone; #113)
                if matches!(spec, SpecSide::Accept) {
                    return Finding::KernelOverstrictCandidate;
                }
                Finding::PrecisionCandidate
            }
        },
    }
}

/// Privileged loads allow uninit stack reads by design
/// Privileged-load stack leniency, shared with the diff whitelist
/// (#90): mini rejects uninitialized stack reads and indirect reads
/// over spilled pointers that the kernel accepts under privilege
/// (allow_uninit_stack / allow_ptr_leaks; CAP_SYS_ADMIN superset rule,
/// kernel/bpf/token.c). Applied by category so it covers fuzzer-
/// generated programs (found empirically as mseed-5-19 in the first
/// kernel-backed campaign, #73). Uninit *register* reads stay
/// soundness candidates — the kernel rejects those too.
pub use crate::diff::privileged_stack_leniency as is_privileged_uninit_stack;

/// Classify a verified program from its environment — the binary-
/// facing wrapper for the campaign runner (#69): reads the concrete
/// report produced by the last [`BpfVerifierEnv::verify`] call. A
/// program that failed at decode time has no concrete report — it is
/// treated as Inconclusive (a non-finding; both sides reject decode
/// errors anyway).
pub fn classify_env(
    env: &BpfVerifierEnv,
    name: &str,
    mini: &SideVerdict,
    mini_reason: Option<&str>,
    kernel: &SideVerdict,
    kernel_reason: Option<&str>,
    strict: bool,
) -> Finding {
    classify_env_with_gap(env, name, mini, mini_reason, kernel, kernel_reason, strict).0
}

/// [`classify_env`] plus the surface-gap kind it detected (for the
/// campaign summary breakdown, #131).
pub fn classify_env_with_gap(
    env: &BpfVerifierEnv,
    name: &str,
    mini: &SideVerdict,
    mini_reason: Option<&str>,
    kernel: &SideVerdict,
    kernel_reason: Option<&str>,
    strict: bool,
) -> (Finding, Option<SurfaceGapKind>) {
    let concrete = env
        .concrete_report
        .as_ref()
        .map(concrete_side)
        .unwrap_or(ConcreteSide::Inconclusive);
    // Model-unsupported failures: the concrete interpreter could not
    // even run the program (unknown helper id, unsupported memory
    // access, prototype mismatch). That is a rand-verifier support gap,
    // not evidence that a kernel-accepted program is unsafe — classify
    // it as a surface gap, never as a finding (#131).
    let mut surface_gap = env
        .concrete_report
        .as_ref()
        .and_then(|report| report.unexpected_failure.as_ref())
        .and_then(|failure| match failure {
            ConcreteFailure::UnknownHelper { .. } => Some(SurfaceGapKind::UnknownHelper),
            ConcreteFailure::CtxReadUnsupported { .. }
            | ConcreteFailure::CtxStoreUnsupported { .. } => Some(SurfaceGapKind::UnmodeledCtx),
            ConcreteFailure::UnsupportedHelperReturn { .. }
            | ConcreteFailure::NonStackBase { .. }
            | ConcreteFailure::HelperArgMismatch { .. } => Some(SurfaceGapKind::Other),
            _ => None,
        });
    // The reject note is the concrete interpreter's informational
    // cross-check of a program the mini pass already rejected. When the
    // kernel rejects too, both verifiers agree on the verdict — the
    // concrete model failing to execute (e.g. an unmodelled helper
    // inside the program) does not mean the models could not judge it.
    // Only a disagreement (the kernel accepted, or has no verdict) turns
    // a concrete cross-check failure into a surface gap.
    if surface_gap.is_none()
        && !matches!(kernel, SideVerdict::Reject { .. })
        && let Some(note) = env
            .concrete_report
            .as_ref()
            .and_then(|report| report.reject_note.as_deref())
    {
        surface_gap = surface_gap_kind(note);
    }
    if surface_gap.is_none() {
        surface_gap = mini_reason.and_then(surface_gap_kind);
    }
    // the spec axis (#113): run the independent safety spec on the
    // decoded program. A spec rejection whose message names an
    // unmodelled surface is a gap, not evidence about the kernel
    // (#131/#135: e.g. `xdp_md.data` has no pointer model yet).
    let spec_verdict = verify_spec_with_cpus(
        env.program_insns(),
        &env.maps,
        env.prog_type(),
        env.nr_cpu_ids(),
    );
    let spec = spec_side(&spec_verdict);
    if surface_gap.is_none()
        && let crate::spec::SpecVerdict::Reject(failure) = &spec_verdict
    {
        surface_gap = surface_gap_kind(&failure.message);
    }
    let finding = classify(&OracleInput {
        name,
        mini,
        mini_reason,
        concrete,
        kernel,
        kernel_reason,
        strict,
        spec,
        surface_gap,
    });
    (finding, surface_gap)
}

/// The first coverage-violation pc of the last verification, if any —
/// the concrete divergence point for triage (#70).
pub fn first_violation_pc(env: &BpfVerifierEnv) -> Option<u32> {
    env.concrete_report
        .as_ref()
        .and_then(|r| r.violations.first())
        .map(|v| v.pc)
}

// ── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::BpfVerifierEnv;
    use crate::error::Verdict;
    use crate::testutil::insn_bytes;

    fn acc() -> SideVerdict {
        SideVerdict::Accept
    }
    fn rej(c: ReasonCategory) -> SideVerdict {
        SideVerdict::Reject { category: c }
    }
    fn skip() -> SideVerdict {
        SideVerdict::Skipped
    }
    fn classify_with(
        mini: SideVerdict,
        concrete: ConcreteSide,
        kernel: SideVerdict,
        name: &str,
        strict: bool,
    ) -> Finding {
        classify_with_spec(mini, concrete, kernel, name, strict, SpecSide::Inconclusive)
    }

    /// `classify_with` plus an explicit spec verdict (#113).
    fn classify_with_spec(
        mini: SideVerdict,
        concrete: ConcreteSide,
        kernel: SideVerdict,
        name: &str,
        strict: bool,
        spec: SpecSide,
    ) -> Finding {
        classify(&OracleInput {
            name,
            mini: &mini,
            mini_reason: None,
            concrete,
            kernel: &kernel,
            kernel_reason: None,
            strict,
            spec,
            surface_gap: None,
        })
    }

    /// `classify_with` plus a kernel rejection message — for the
    /// strict-mode `!root` message whitelist tests.
    fn classify_with_kernel_reason(
        mini: SideVerdict,
        concrete: ConcreteSide,
        kernel: SideVerdict,
        kernel_reason: Option<&str>,
        strict: bool,
    ) -> Finding {
        classify(&OracleInput {
            name: "p",
            mini: &mini,
            mini_reason: None,
            concrete,
            kernel: &kernel,
            kernel_reason,
            strict,
            spec: SpecSide::Inconclusive,
            surface_gap: None,
        })
    }

    /// Strict mode: kernel rejections carrying the literal "for !root"
    /// are unprivileged-only design rules (v0.7 m5 empirical: "R6
    /// variable stack access prohibited for !root" is StackBounds
    /// category, not PointerArith) — whitelisted by message. Genuine
    /// StackBounds rejections stay precision candidates.
    /// #131: a surface gap outranks every finding bucket — "cannot
    /// parse" is never "the kernel is wrong" — and is not a finding.
    #[test]
    fn surface_gap_outranks_findings() {
        let mut input = OracleInput {
            name: "p",
            mini: &SideVerdict::Accept,
            mini_reason: None,
            concrete: ConcreteSide::Safe,
            kernel: &SideVerdict::Accept,
            kernel_reason: None,
            strict: false,
            spec: SpecSide::Reject,
            surface_gap: Some(SurfaceGapKind::UnknownMapFd),
        };
        // without the gap this pair is a kernel-unsound candidate
        input.surface_gap = None;
        assert_eq!(classify(&input), Finding::KernelUnsoundCandidate);
        input.surface_gap = Some(SurfaceGapKind::UnknownMapFd);
        assert_eq!(classify(&input), Finding::SurfaceGap);
        assert!(!Finding::SurfaceGap.is_finding());
    }

    /// The message matcher mirrors the strings decode/exec already
    /// produce, so the oracle does not need a second taxonomy.
    #[test]
    fn surface_gap_messages() {
        assert_eq!(
            surface_gap_kind("unsupported instruction 0xdb: ..."),
            Some(SurfaceGapKind::DecodeUnsupported)
        );
        assert_eq!(
            surface_gap_kind("unknown map fd 0"),
            Some(SurfaceGapKind::UnknownMapFd)
        );
        assert_eq!(
            surface_gap_kind("unknown kfunc (no BTF support)"),
            Some(SurfaceGapKind::UnknownKfunc)
        );
        assert_eq!(
            surface_gap_kind("at insn 3: unknown helper 17"),
            Some(SurfaceGapKind::UnknownHelper)
        );
        assert_eq!(surface_gap_kind("invalid read from stack"), None);
        // an invalid ctx access is a verdict, not a surface gap (#195)
        assert_eq!(
            surface_gap_kind("invalid bpf_context access off=8 size=4"),
            None
        );
        assert_eq!(
            surface_gap_kind("ctx load of unmodeled field __sk_buff.data"),
            Some(SurfaceGapKind::UnmodeledCtx)
        );
    }

    fn outcome_clean() -> crate::runtime::RuntimeOutcome {
        crate::runtime::RuntimeOutcome {
            status: crate::runtime::RuntimeStatus::Clean,
            trace: crate::runtime::TraceSummary::default(),
        }
    }

    fn outcome_violation() -> crate::runtime::RuntimeOutcome {
        crate::runtime::RuntimeOutcome {
            status: crate::runtime::RuntimeStatus::Violation(crate::runtime::Violation::new(
                3,
                "r1 += -520".to_string(),
                crate::runtime::GapClass::G1,
                "stack",
                -520,
                8,
                "store outside the stack frame",
            )),
            trace: crate::runtime::TraceSummary::default(),
        }
    }

    /// The P2-2 status model: exactly one status per finding shape, `None`
    /// for non-finding outcomes. The status strings are the artifact
    /// contract (summary `by_status`, manifests, meta.json).
    #[test]
    fn finding_status_matrix() {
        let acc = SideVerdict::Accept;
        let rej = || SideVerdict::Reject {
            category: ReasonCategory::StackBounds,
        };
        let skip = SideVerdict::Skipped;
        let clean = outcome_clean();
        let violation = outcome_violation();

        // kernel ACCEPT + runtime violation
        assert_eq!(
            finding_status(&acc, &violation, false, false, None),
            Some(FindingStatus::KernelAcceptRuntimeViolation)
        );
        // kernel ACCEPT + claim mismatch (no runtime violation)
        assert_eq!(
            finding_status(&acc, &clean, true, false, None),
            Some(FindingStatus::KernelAcceptClaimMismatch)
        );
        // kernel ACCEPT + clean without a claim mismatch: no finding state
        assert_eq!(finding_status(&acc, &clean, false, false, None), None);
        // kernel REJECT + runtime-safe: overstrict
        assert_eq!(
            finding_status(&rej(), &clean, false, false, None),
            Some(FindingStatus::KernelRejectRuntimeSafe)
        );
        // kernel REJECT + runtime violation: the verifier did its job
        assert_eq!(finding_status(&rej(), &violation, false, false, None), None);
        // skipped kernel column + violation: model-only
        assert_eq!(
            finding_status(&skip, &violation, false, false, None),
            Some(FindingStatus::ModelOnly)
        );
        // skipped kernel column + clean: no finding state
        assert_eq!(finding_status(&skip, &clean, false, false, None), None);

        // the status names are the artifact contract — one spelling
        assert_eq!(
            [
                FindingStatus::KernelInvariantFail.name(),
                FindingStatus::KernelAcceptRuntimeViolation.name(),
                FindingStatus::KernelAcceptClaimMismatch.name(),
                FindingStatus::KernelRejectRuntimeSafe.name(),
                FindingStatus::ModelOnly.name(),
            ],
            [
                "kernel-invariant-fail",
                "kernel-accept+runtime-violation",
                "kernel-accept+claim-mismatch",
                "kernel-reject+runtime-safe",
                "model-only",
            ]
        );
    }

    /// A reg-invariants rejection message marks a kernel-invariant-fail;
    /// ordinary rejections under the same flag do not (the flag alone is
    /// not the signal — same markers as tools/validate_flag_matrix.py).
    #[test]
    fn finding_status_kernel_invariant_fail() {
        let rej = SideVerdict::Reject {
            category: ReasonCategory::StackBounds,
        };
        let clean = outcome_clean();
        assert!(is_kernel_invariant_fail_message(
            "REG INVARIANTS VIOLATION (2): r6 bad r64"
        ));
        assert!(is_kernel_invariant_fail_message(
            "verifier bug: mark_reg_unknown"
        ));
        assert!(!is_kernel_invariant_fail_message(
            "invalid stack off=-520 size=8"
        ));
        assert_eq!(
            finding_status(
                &rej,
                &clean,
                false,
                true,
                Some("REG INVARIANTS VIOLATION (2): r6 bad r64"),
            ),
            Some(FindingStatus::KernelInvariantFail)
        );
        // the invariant-fail status outranks the overstrict status, but
        // only with the reg-invariants flag loaded
        assert_eq!(
            finding_status(
                &rej,
                &clean,
                false,
                false,
                Some("REG INVARIANTS VIOLATION (2): r6 bad r64"),
            ),
            Some(FindingStatus::KernelRejectRuntimeSafe)
        );
        // an ordinary rejection under the flag stays overstrict
        assert_eq!(
            finding_status(
                &rej,
                &clean,
                false,
                true,
                Some("invalid stack off=-520 size=8"),
            ),
            Some(FindingStatus::KernelRejectRuntimeSafe)
        );
    }

    #[test]
    fn strict_whitelist_for_root_message() {
        let s = ReasonCategory::StackBounds;
        // "R6 variable stack access prohibited for !root, var_off=..."
        // — the mseed-99399-20/-97 shape → design behaviour
        assert_eq!(
            classify_with_kernel_reason(
                acc(),
                ConcreteSide::Safe,
                rej(s),
                Some("R6 variable stack access prohibited for !root, var_off=0xffff... off=0"),
                true,
            ),
            Finding::Whitelisted
        );
        // a genuine stack-bounds rejection (not a !root rule) stays a
        // precision candidate even in strict mode
        assert_eq!(
            classify_with_kernel_reason(
                acc(),
                ConcreteSide::Safe,
                rej(s),
                Some("invalid stack off=-520 size=8"),
                true,
            ),
            Finding::PrecisionCandidate
        );
        // outside strict mode the message rule does not apply — the
        // rejection stays a precision candidate
        assert_eq!(
            classify_with_kernel_reason(
                acc(),
                ConcreteSide::Safe,
                rej(s),
                Some("R6 variable stack access prohibited for !root, var_off=0xffff... off=0"),
                false,
            ),
            Finding::PrecisionCandidate
        );
    }

    #[test]
    fn strict_pointer_category_does_not_hide_regular_rejections() {
        assert_eq!(
            classify_with_kernel_reason(
                acc(),
                ConcreteSide::Safe,
                rej(ReasonCategory::PointerArith),
                Some("R0 invalid mem access 'scalar'"),
                true,
            ),
            Finding::PrecisionCandidate
        );
        assert_eq!(
            classify_with_kernel_reason(
                acc(),
                ConcreteSide::Safe,
                rej(ReasonCategory::PointerArith),
                Some("pointer arithmetic prohibited for !root"),
                true,
            ),
            Finding::Whitelisted
        );
    }

    /// Strict mode: the unprivileged stack-write rule
    /// (check_stack_write_fixed_off without bpf_capable) leaves the
    /// unwritten bytes of a partially covered slot uninitialized; mini
    /// models the privileged rule (the slot's remainder becomes MISC),
    /// so a mini ACCEPT + kernel "invalid read from stack" is the
    /// privileged-model design difference (mseed-202608161-12581: 4-byte
    /// store at -8, 4-byte load at -4). Outside strict mode the kernel
    /// uses the privileged rule too and accepts — the rejection stays a
    /// precision candidate there.
    #[test]
    fn strict_whitelist_unprivileged_partial_store() {
        let s = ReasonCategory::UninitRead;
        let reason = Some("invalid read from stack off -4+0 size 4");
        assert_eq!(
            classify_with_kernel_reason(acc(), ConcreteSide::Safe, rej(s), reason, true),
            Finding::Whitelisted
        );
        assert_eq!(
            classify_with_kernel_reason(acc(), ConcreteSide::Safe, rej(s), reason, false),
            Finding::PrecisionCandidate
        );
    }

    /// The spec axis (#113): spec REJECT + kernel ACCEPT is a
    /// kernel-unsound candidate; spec ACCEPT + kernel REJECT is a
    /// kernel-overstrict candidate; an inconclusive spec keeps the
    /// classic rules.
    #[test]
    fn classify_matrix_with_spec() {
        let u = ReasonCategory::UninitRead;
        let acc = || SideVerdict::Accept;
        let rej = || SideVerdict::Reject { category: u };
        // spec REJECT + kernel ACCEPT (concrete safe, mini accept) →
        // kernel-unsound candidate
        assert_eq!(
            classify_with_spec(
                acc(),
                ConcreteSide::Safe,
                acc(),
                "p",
                false,
                SpecSide::Reject
            ),
            Finding::KernelUnsoundCandidate
        );
        // ... even when mini also rejects (spec independently agrees)
        assert_eq!(
            classify_with_spec(
                rej(),
                ConcreteSide::Safe,
                acc(),
                "p",
                false,
                SpecSide::Reject
            ),
            Finding::KernelUnsoundCandidate
        );
        // the name whitelist outranks the spec axis
        assert_eq!(
            classify_with_spec(
                rej(),
                ConcreteSide::Safe,
                acc(),
                "stack_write_before_read",
                false,
                SpecSide::Reject
            ),
            Finding::Whitelisted
        );
        // the concrete witness axis outranks the spec: a concretely
        // unsafe program is a model bug, not a spec finding
        assert_eq!(
            classify_with_spec(
                acc(),
                ConcreteSide::Unsafe,
                acc(),
                "p",
                false,
                SpecSide::Reject
            ),
            Finding::RvSoundnessBug
        );
        // spec ACCEPT + kernel REJECT (concrete safe, mini accept) →
        // kernel-overstrict candidate (outranks precision-candidate)
        assert_eq!(
            classify_with_spec(
                acc(),
                ConcreteSide::Safe,
                rej(),
                "p",
                false,
                SpecSide::Accept
            ),
            Finding::KernelOverstrictCandidate
        );
        // both sides reject: the classic whitelisted rules stay (the
        // spec does not override a mini+spec double reject against the
        // kernel)
        assert_eq!(
            classify_with_spec(
                rej(),
                ConcreteSide::Safe,
                rej(),
                "p",
                false,
                SpecSide::Accept
            ),
            Finding::Whitelisted
        );
        // inconclusive spec → classic rules
        assert_eq!(
            classify_with_spec(
                acc(),
                ConcreteSide::Safe,
                rej(),
                "p",
                false,
                SpecSide::Inconclusive
            ),
            Finding::PrecisionCandidate
        );
        // kernel REJECT + spec REJECT + concrete safe + mini accept →
        // precision candidate (spec agrees with the kernel, but the
        // kernel-side rejection of a concretely safe program stays a
        // precision candidate — the classic path)
        assert_eq!(
            classify_with_spec(
                acc(),
                ConcreteSide::Safe,
                rej(),
                "p",
                false,
                SpecSide::Reject
            ),
            Finding::PrecisionCandidate
        );
    }

    /// Every row of the classification matrix plus the precedence
    /// conflicts.
    #[test]
    fn classify_matrix_all_rows() {
        let u = ReasonCategory::UninitRead;
        let s = ReasonCategory::StackBounds;

        // agree: everything accepts
        assert_eq!(
            classify_with(acc(), ConcreteSide::Safe, acc(), "p", false),
            Finding::Agree
        );
        // agree: everything rejects (concrete also fails)
        assert_eq!(
            classify_with(rej(u), ConcreteSide::Unsafe, rej(u), "p", false),
            Finding::Agree
        );
        // rv precision gap: mini rejects what the kernel accepts
        assert_eq!(
            classify_with(rej(s), ConcreteSide::Safe, acc(), "p", false),
            Finding::RvPrecisionGap
        );
        // precision candidate: kernel rejects a concretely safe program
        // that mini accepts
        assert_eq!(
            classify_with(acc(), ConcreteSide::Safe, rej(s), "p", false),
            Finding::PrecisionCandidate
        );
        // both reject (different categories) — not a precision
        // candidate: the kernel is not rejecting a program mini sees
        // as safe
        assert_eq!(
            classify_with(rej(u), ConcreteSide::Safe, rej(s), "p", false),
            Finding::Whitelisted
        );
        // same-reason reject: intended agreement, not a finding
        assert_eq!(
            classify_with(rej(u), ConcreteSide::Safe, rej(u), "p", false),
            Finding::Whitelisted
        );
        // soundness candidate: kernel accepts a concretely unsafe program
        assert_eq!(
            classify_with(rej(u), ConcreteSide::Unsafe, acc(), "p", false),
            Finding::SoundnessCandidate
        );
        // rv soundness bug: mini accepts a concretely unsafe program
        assert_eq!(
            classify_with(acc(), ConcreteSide::Unsafe, rej(u), "p", false),
            Finding::RvSoundnessBug
        );
        assert_eq!(
            classify_with(acc(), ConcreteSide::Unsafe, acc(), "p", false),
            Finding::RvSoundnessBug
        );
        // inconclusive concrete → non-finding
        assert_eq!(
            classify_with(rej(u), ConcreteSide::Inconclusive, acc(), "p", false),
            Finding::Inconclusive
        );
        // kernel skipped (unprivileged run)
        assert_eq!(
            classify_with(acc(), ConcreteSide::Safe, skip(), "p", false),
            Finding::Skipped
        );
        // the model bug still surfaces without the kernel
        assert_eq!(
            classify_with(acc(), ConcreteSide::Unsafe, skip(), "p", false),
            Finding::RvSoundnessBug
        );
    }

    /// The diff whitelist (name-based) and the strict-mode `!root`
    /// rules never count as findings.
    #[test]
    fn whitelist_name_and_strict() {
        let u = ReasonCategory::UninitRead;
        // v0.6 kernel-accepts fixtures are whitelisted by name
        assert_eq!(
            classify_with(
                rej(ReasonCategory::Complexity),
                ConcreteSide::Safe,
                acc(),
                "complexity_limit",
                false
            ),
            Finding::Whitelisted
        );
        assert_eq!(
            classify_with(
                rej(u),
                ConcreteSide::Unsafe,
                acc(),
                "stack_write_before_read",
                false
            ),
            Finding::Whitelisted
        );
        // the same pair under a fuzzer-generated name is whitelisted
        // too — mini's exploration budget is a category-based design
        // difference (#90)
        assert_eq!(
            classify_with(
                rej(ReasonCategory::Complexity),
                ConcreteSide::Safe,
                acc(),
                "seed-1-3",
                false
            ),
            Finding::Whitelisted
        );
        // strict mode whitelists the !root kernel rules even when mini
        // rejects for a different reason...
        assert_eq!(
            classify_with(
                rej(u),
                ConcreteSide::Safe,
                rej(ReasonCategory::PointerArith),
                "seed-1-3",
                true
            ),
            Finding::Whitelisted
        );
        // ...but in the default mode both sides reject — an intended
        // agreement, not a precision candidate
        assert_eq!(
            classify_with(
                rej(u),
                ConcreteSide::Safe,
                rej(ReasonCategory::PointerArith),
                "seed-1-3",
                false
            ),
            Finding::Whitelisted
        );
    }

    /// Strict mode: a kernel loop rejection with a mini ACCEPT is a
    /// precision candidate, not whitelisted Spectre-v1 hardening — the
    /// speculative sanitization (bypass_spec_v1 = false) explores
    /// dead branches with sanitized registers, and a dead back edge
    /// makes the speculative state repeat exactly until
    /// is_state_visited() rejects the program with "infinite loop
    /// detected" (kernel/bpf/states.c, a doomed-work side effect). The
    /// program's real paths terminate: the concrete run is safe and
    /// the privileged load accepts the same program.
    #[test]
    fn strict_speculative_loop_is_precision_candidate() {
        assert_eq!(
            classify_with_kernel_reason(
                acc(),
                ConcreteSide::Safe,
                rej(ReasonCategory::Loop),
                Some("infinite loop detected at insn 1"),
                true,
            ),
            Finding::PrecisionCandidate
        );
        // outside strict mode the shape is a precision candidate too
        // (the privileged kernel never sanitizes speculative paths)
        assert_eq!(
            classify_with_kernel_reason(
                acc(),
                ConcreteSide::Safe,
                rej(ReasonCategory::Loop),
                Some("infinite loop detected at insn 1"),
                false,
            ),
            Finding::PrecisionCandidate
        );
    }

    /// Issue #170: the strict speculative-path false reject also shows
    /// up as a Complexity budget reject (register-compared bounded
    /// loop: `seed-20261013-2`, `BPF program is too large. Processed
    /// 1000001 insn`) instead of the exact-repeat Loop reject. The
    /// kernel-side false reject stays unwhitelisted for both categories;
    /// with spec ACCEPT it is a kernel-overstrict candidate, explained
    /// by docs/loop-complexity-audit.md.
    #[test]
    fn strict_speculative_loop_budget_is_kernel_false_reject() {
        let kernel_reason = "BPF program is too large. Processed 1000001 insn";
        let kernel_budget = rej(ReasonCategory::Complexity);
        assert_eq!(
            classify_with_kernel_reason(
                acc(),
                ConcreteSide::Safe,
                kernel_budget.clone(),
                Some(kernel_reason),
                true,
            ),
            Finding::PrecisionCandidate
        );
        let mini = acc();
        let input = OracleInput {
            name: "seed-20261013-2",
            mini: &mini,
            mini_reason: None,
            concrete: ConcreteSide::Safe,
            kernel: &kernel_budget,
            kernel_reason: Some(kernel_reason),
            strict: true,
            spec: SpecSide::Accept,
            surface_gap: None,
        };
        assert_eq!(classify(&input), Finding::KernelOverstrictCandidate);
        // no fingerprint may suppress it: K-1b has the same mechanism
        assert!(crate::diff::whitelisted("seed-20261013-2", &mini, &kernel_budget, None).is_none());
        assert!(
            crate::diff::whitelisted("loop4", &mini, &kernel_budget, None).is_none(),
            "K-1b shaped bounded loop must stay a finding"
        );
    }

    /// Every corpus fixture classifies consistently with the v0.6
    /// privileged diff run (match / match-reject / kernel-accepts-
    /// whitelisted): no fixture produces a finding. The kernel verdict
    /// is injected from the v0.6 empirical table so the test runs
    /// unprivileged too.
    #[test]
    fn corpus_reproduction_v06() {
        // remaining kernel-accepts reject fixtures (the computed-offset
        // and pointer-arith fixtures moved to accept in #87, the
        // complexity_limit fixture in #97 — kernel-style dead-slot
        // pruning explores it within the limits, like the privileged
        // kernel)
        let kernel_accepts = [
            "stack_write_before_read",
            // the privileged kernel allows uninitialized stack reads
            // (bpf_allow_uninit_stack); the strict kernel rejects
            "narrow_read_uninit",
        ];
        for dir in ["tests/programs/accept", "tests/programs/reject"] {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if !path.is_file() || path.extension().is_some() {
                    continue;
                }
                let name = path.file_stem().unwrap().to_str().unwrap().to_string();
                let bytes = std::fs::read(&path).unwrap();

                let mut env = BpfVerifierEnv::new();
                env.setup_prog_bytes(&bytes).unwrap();
                let verdict = env.verify().unwrap();
                let mini = match &verdict {
                    Verdict::Safe => acc(),
                    Verdict::Unsafe(failure) => rej(crate::diff::categorize_mini_reason(failure)),
                };
                let concrete = match env.concrete_report.as_ref() {
                    Some(report) => concrete_side(report),
                    // decode-error rejects have no concrete run
                    None => continue,
                };

                // kernel verdict from the v0.6 privileged run: all
                // accept fixtures accepted; the five kernel-accepts
                // reject fixtures accepted; the remaining reject
                // fixtures rejected (with mini's own category — the
                // v0.6 run compared reason categories separately)
                let kernel = if dir.ends_with("accept") || kernel_accepts.contains(&name.as_str()) {
                    acc()
                } else {
                    match &mini {
                        SideVerdict::Reject { category } => rej(*category),
                        _ => skip(),
                    }
                };

                let finding = classify(&OracleInput {
                    name: &name,
                    mini: &mini,
                    mini_reason: None,
                    concrete,
                    kernel: &kernel,
                    kernel_reason: None,
                    strict: false,
                    spec: SpecSide::Inconclusive,
                    surface_gap: None,
                });
                match dir {
                    "tests/programs/accept" => assert_eq!(finding, Finding::Agree, "{name}"),
                    _ => {
                        if kernel_accepts.contains(&name.as_str()) {
                            assert_eq!(finding, Finding::Whitelisted, "{name}");
                        } else {
                            assert!(!finding.is_finding(), "{name}: {finding:?}");
                        }
                    }
                }
            }
        }
    }

    /// The structured concrete verdict is set correctly by the
    /// pipeline: clean accept, reject-that-also-fails, reject-that-
    /// executes (precision candidate), and the inconclusive loop.
    #[test]
    fn concrete_side_detection() {
        // clean accept: mov r0, 42; exit
        let insns = [insn_bytes(0xb7, 0, 0, 0, 42), insn_bytes(0x95, 0, 0, 0, 0)];
        let (verdict, env) = verify_bytes(&insns);
        assert!(matches!(verdict, Verdict::Safe));
        assert_eq!(
            concrete_side(env.concrete_report.as_ref().unwrap()),
            ConcreteSide::Safe
        );

        // reject that also fails concretely: r0 = 1; r0 += r2 (uninit); exit
        let insns = [
            insn_bytes(0xb7, 0, 0, 0, 1),
            insn_bytes(0x0f, 0, 2, 0, 0),
            insn_bytes(0x95, 0, 0, 0, 0),
        ];
        let (verdict, env) = verify_bytes(&insns);
        assert!(matches!(verdict, Verdict::Unsafe(_)));
        assert_eq!(
            concrete_side(env.concrete_report.as_ref().unwrap()),
            ConcreteSide::Unsafe
        );

        // reject that executes concretely (nano: unreachable insn)
        let insns = [
            insn_bytes(0xb7, 0, 0, 0, 1),
            insn_bytes(0x05, 0, 0, 1, 0), // jmp +1
            insn_bytes(0xb7, 0, 0, 0, 0),
            insn_bytes(0x95, 0, 0, 0, 0),
        ];
        let (verdict, env) = verify_bytes(&insns);
        assert!(matches!(verdict, Verdict::Unsafe(_)));
        assert_eq!(
            concrete_side(env.concrete_report.as_ref().unwrap()),
            ConcreteSide::Safe
        );

        // inconclusive: never-converging loop
        let insns = [
            insn_bytes(0xb7, 0, 0, 0, 0),
            insn_bytes(0x07, 0, 0, 0, 1),  // r0 += 1
            insn_bytes(0x05, 0, 0, -2, 0), // jmp -2
        ];
        let (verdict, env) = verify_bytes(&insns);
        assert!(matches!(verdict, Verdict::Unsafe(_)));
        assert_eq!(
            concrete_side(env.concrete_report.as_ref().unwrap()),
            ConcreteSide::Inconclusive
        );
    }

    fn verify_bytes(insns: &[[u8; 8]]) -> (Verdict, BpfVerifierEnv) {
        let bytes: Vec<u8> = insns.iter().flatten().copied().collect();
        let mut env = BpfVerifierEnv::new();
        env.setup_prog_bytes(&bytes).unwrap();
        let verdict = env.verify().unwrap();
        (verdict, env)
    }

    /// The env-facing wrapper reads the pipeline's concrete report and
    /// classifies — the campaign runner's entry point (#69).
    #[test]
    fn classify_env_wrapper() {
        // clean accept + kernel skipped (unprivileged run)
        let insns = [insn_bytes(0xb7, 0, 0, 0, 42), insn_bytes(0x95, 0, 0, 0, 0)];
        let (verdict, env) = verify_bytes(&insns);
        assert!(matches!(verdict, Verdict::Safe));
        let finding = classify_env(&env, "seed-0-0", &acc(), None, &skip(), None, false);
        assert_eq!(finding, Finding::Skipped);

        // reject-that-executes + kernel reject with a different reason
        // → precision candidate (the v0.7 target path)
        let insns = [
            insn_bytes(0xb7, 0, 0, 0, 1),
            insn_bytes(0x05, 0, 0, 1, 0), // jmp +1
            insn_bytes(0xb7, 0, 0, 0, 0),
            insn_bytes(0x95, 0, 0, 0, 0),
        ];
        let (verdict, env) = verify_bytes(&insns);
        assert!(matches!(verdict, Verdict::Unsafe(_)));
        let mini = rej(ReasonCategory::Unreachable);
        let kernel = rej(ReasonCategory::UninitRead);
        let finding = classify_env(&env, "seed-0-1", &mini, None, &kernel, None, false);
        assert_eq!(finding, Finding::Whitelisted);

        // decode-error program: no concrete report → inconclusive
        // (non-finding; both sides reject decode errors anyway)
        let insns = [
            insn_bytes(0xb7, 0, 0, 0, 1),
            insn_bytes(0xef, 0, 0, 0, 0), // unknown opcode
            insn_bytes(0x95, 0, 0, 0, 0),
        ];
        let (verdict, env) = verify_bytes(&insns);
        assert!(matches!(verdict, Verdict::Unsafe(_)));
        let finding = classify_env(
            &env,
            "seed-0-2",
            &rej(ReasonCategory::Other),
            None,
            &rej(ReasonCategory::Other),
            None,
            false,
        );
        assert_eq!(finding, Finding::Inconclusive);
    }

    /// The reject note is the concrete interpreter's informational
    /// cross-check of a program the mini pass already rejected: when the
    /// kernel rejects too, both verifiers agree on the verdict and the
    /// note is not a surface gap (#189: calls__025, pseudo_func__000).
    #[test]
    fn reject_note_is_not_a_surface_gap_when_the_kernel_rejects() {
        // r1 = 0; exit — mini rejects (r0 uninitialized at exit)
        let insns = [insn_bytes(0xb7, 1, 0, 0, 0), insn_bytes(0x95, 0, 0, 0, 0)];
        let (verdict, mut env) = verify_bytes(&insns);
        assert!(matches!(verdict, Verdict::Unsafe(_)));
        env.concrete_report
            .as_mut()
            .expect("concrete report")
            .reject_note =
            Some("concrete cross-check: also fails at insn 0: unknown helper 181".to_string());
        let mini_reason = "r0 is not a scalar value at exit";
        let mini = rej(ReasonCategory::Other);

        // kernel rejects too: the note is a cross-check of a program
        // both verifiers already rejected, not a surface gap
        let (finding, gap) = classify_env_with_gap(
            &env,
            "seed-0-3",
            &mini,
            Some(mini_reason),
            &rej(ReasonCategory::Other),
            None,
            false,
        );
        assert_eq!(gap, None);
        assert_ne!(finding, Finding::SurfaceGap);

        // kernel accepts: the models disagree with the kernel and the
        // concrete cross-check names an unmodelled helper — a gap
        let (finding, gap) = classify_env_with_gap(
            &env,
            "seed-0-3",
            &mini,
            Some(mini_reason),
            &acc(),
            None,
            false,
        );
        assert_eq!(gap, Some(SurfaceGapKind::UnknownHelper));
        assert_eq!(finding, Finding::SurfaceGap);
    }

    /// The privileged uninit-stack design difference whitelists by
    /// category (empirical: mseed-5-19 in the first kernel-backed
    /// campaign, #73) — the fuzzer-side counterpart of the v0.6
    /// `stack_write_before_read` whitelist. Uninit *register* reads
    /// stay soundness candidates.
    #[test]
    fn whitelist_privileged_uninit_stack() {
        // r2 = 10; r0 = *(u64 *)(r10 - 8); exit — the mseed-5-19 shape
        let insns = [
            insn_bytes(0xb7, 2, 0, 0, 10),
            insn_bytes(0x79, 0, 10, -8, 0),
            insn_bytes(0x95, 0, 0, 0, 0),
        ];
        let (verdict, env) = verify_bytes(&insns);
        assert!(matches!(verdict, Verdict::Unsafe(_)));
        let mini = rej(ReasonCategory::UninitRead);

        // stack-slot uninit + kernel accept = privileged design
        // behaviour (allow_uninit_stack)
        let reason = "stack slot at offset -8 is uninitialized (write before read)";
        let finding = classify_env(&env, "mseed-5-19", &mini, Some(reason), &acc(), None, false);
        assert_eq!(finding, Finding::Whitelisted);

        // register uninit + kernel accept stays a soundness candidate
        // (the kernel rejects those — an accept would be a real bug)
        let reason = "register r2 is uninitialized";
        let finding = classify_env(&env, "mseed-x", &mini, Some(reason), &acc(), None, false);
        assert_eq!(finding, Finding::SoundnessCandidate);
    }
}
