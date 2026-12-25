// ── Control flow graph checks (nano pass) ───────────────────────────────────

use crate::error::VerificationFailure;
use crate::insn::BpfInsn;

/// Relative target of a `BPF_PSEUDO_CALL`: the kernel encodes the
/// offset in `imm` as an `i32` and the target is `pc + 1 + imm`. The
/// sum is computed in `i64` so a huge immediate (e.g. `i32::MAX`, the
/// `calls-50` selftest) cannot overflow `i32`; callers range-check the
/// result against the program length.
pub(crate) fn call_target(pc: u32, offset: i32) -> i64 {
    pc as i64 + 1 + offset as i64
}

/// Collect subprogram entry points (#100): the main program at index 0
/// plus every BPF_PSEUDO_CALL and BPF_PSEUDO_FUNC target, sorted (the
/// kernel's add_subprogs / `subprog_info` / find_subprog — it scans
/// both `bpf_pseudo_call` and `bpf_pseudo_func` insns). A target
/// beyond the program is rejected here (kernel: "call to invalid
/// destination").
pub fn add_subprog(insns: &[BpfInsn]) -> Result<Vec<u32>, VerificationFailure> {
    let mut starts = vec![0u32];
    for (pc, insn) in insns.iter().enumerate() {
        let (offset, what) = match insn {
            BpfInsn::CallSub { offset } => (*offset, "call"),
            BpfInsn::LdPseudoFunc { offset, .. } => (*offset, "callback"),
            _ => continue,
        };
        let target = call_target(pc as u32, offset);
        if target < 0 || target as usize >= insns.len() {
            return Err(VerificationFailure::new(
                pc as u32,
                format!("{what} target {target} is out of the program"),
            ));
        }
        let target = target as u32;
        if !starts.contains(&target) {
            starts.push(target);
        }
    }
    starts.sort_unstable();
    Ok(starts)
}

/// Return the [start, end) range of the subprogram that contains `insn_idx`.
pub(crate) fn find_subprog_range(insn_idx: u32, subprogs: &[u32], insn_cnt: u32) -> (u32, u32) {
    let start = subprogs
        .iter()
        .rfind(|&&s| s <= insn_idx)
        .copied()
        .unwrap_or(0);
    let end = subprogs
        .iter()
        .find(|&&s| s > insn_idx)
        .copied()
        .unwrap_or(insn_cnt);
    (start, end)
}

/// Static stack usage per subprogram from direct R10-based accesses.
fn direct_stack_depths(insns: &[BpfInsn], subprogs: &[u32]) -> Vec<usize> {
    let insn_cnt = insns.len() as u32;
    let mut depth = vec![0usize; subprogs.len()];
    for (i, &start) in subprogs.iter().enumerate() {
        let end = subprogs.get(i + 1).copied().unwrap_or(insn_cnt);
        for pc in start..end {
            let (off, size) = match &insns[pc as usize] {
                BpfInsn::LdMem {
                    base: 10,
                    offset,
                    size,
                    ..
                }
                | BpfInsn::StMem {
                    base: 10,
                    offset,
                    size,
                    ..
                }
                | BpfInsn::StMemImm {
                    base: 10,
                    offset,
                    size,
                    ..
                } => (*offset, size.bytes()),
                _ => continue,
            };
            // widen before negating: `off` is an i16, so `-off` would
            // overflow at i16::MIN (a program-controlled offset, #223)
            let use_bytes = (-(off as i64) + size as i64).max(0) as usize;
            depth[i] = depth[i].max(use_bytes.div_ceil(8) * 8);
        }
    }
    depth
}

/// Check every static call chain against its per-subprogram stack budget.
fn check_stack_call_chains(
    insns: &[BpfInsn],
    subprogs: &[u32],
    depth: &[usize],
) -> Result<(), VerificationFailure> {
    use crate::state::STACK_SIZE;

    fn visit(
        idx: usize,
        insns: &[BpfInsn],
        subprogs: &[u32],
        depth: &[usize],
        chain: &mut Vec<usize>,
    ) -> Result<(), VerificationFailure> {
        let insn_cnt = insns.len() as u32;
        let (start, end) = find_subprog_range(subprogs[idx], subprogs, insn_cnt);
        for pc in start..end {
            if let BpfInsn::CallSub { offset } = &insns[pc as usize] {
                let target = call_target(pc, *offset);
                let Some(callee) = subprogs.iter().position(|&s| s as i64 == target) else {
                    continue;
                };
                if chain.contains(&callee) {
                    // the kernel's mark_recursive_subprogs names a call of
                    // the main program with its own message
                    let message = if subprogs[callee] == 0 {
                        "recursive call of the main program".to_string()
                    } else {
                        format!("recursive subprogram call to entry {}", subprogs[callee])
                    };
                    return Err(VerificationFailure::new(pc, message));
                }
                chain.push(callee);
                if chain.len() > crate::state::MAX_CALL_FRAMES {
                    return Err(VerificationFailure::new(
                        pc,
                        format!("the call stack of {} frames is too deep", chain.len() - 1),
                    ));
                }
                let total: usize = chain.iter().map(|&c| depth[c]).sum();
                if total > STACK_SIZE {
                    return Err(VerificationFailure::new(
                        pc,
                        format!(
                            "combined stack size of {} calls is {}. Too large",
                            chain.len(),
                            total
                        ),
                    ));
                }
                visit(callee, insns, subprogs, depth, chain)?;
                chain.pop();
            }
        }
        Ok(())
    }
    visit(0, insns, subprogs, depth, &mut vec![0usize])
}

/// The kernel's `check_max_stack_depth` (kernel/bpf/verifier.c): each
/// subprogram's static stack usage is summed along every call chain. The
/// static pass accounts for direct R10 accesses and rejects recursive call
/// graphs, including recursion on a branch that is infeasible at runtime.
pub fn check_combined_stack_depth(
    insns: &[BpfInsn],
    subprogs: &[u32],
) -> Result<(), VerificationFailure> {
    let depth = direct_stack_depths(insns, subprogs);
    check_stack_call_chains(insns, subprogs, &depth)
}

fn stack_access(insn: &BpfInsn) -> Option<(u8, i16, usize)> {
    match insn {
        BpfInsn::LdMem {
            base, offset, size, ..
        }
        | BpfInsn::StMem {
            base, offset, size, ..
        }
        | BpfInsn::StMemImm {
            base, offset, size, ..
        } => Some((*base, *offset, size.bytes())),
        _ => None,
    }
}

/// Resolve which subprogram owns a stack frame in an abstract state.
fn frame_subprog_entry(
    state: &crate::state::VerifierState,
    frameno: u8,
    insns: &[BpfInsn],
) -> Option<u32> {
    if frameno == 0 {
        return Some(0);
    }
    if frameno > state.curframe {
        return None;
    }
    let return_pc = if frameno == state.curframe {
        state.ret_pc
    } else {
        state.saved.get(frameno as usize)?.ret_pc
    };
    let call_pc = return_pc.checked_sub(1)?;
    let BpfInsn::CallSub { offset } = insns.get(call_pc as usize)? else {
        return None;
    };
    Some((call_pc as i64 + 1 + *offset as i64) as u32)
}

/// Add stack use through R10-derived aliases using the mini's per-PC
/// abstract states, then apply the same static call-chain limit. The base
/// register is live at each access, so liveness cleaning preserves its
/// stack provenance in these states.
pub(crate) fn check_combined_stack_depth_with_states(
    insns: &[BpfInsn],
    subprogs: &[u32],
    states: &std::collections::HashMap<u32, Vec<crate::state::VerifierState>>,
) -> Result<(), VerificationFailure> {
    let mut depth = direct_stack_depths(insns, subprogs);
    for (&pc, states_at_pc) in states {
        let Some((base, offset, size)) = insns.get(pc as usize).and_then(stack_access) else {
            continue;
        };
        for state in states_at_pc {
            let crate::state::RegState::PtrToStack {
                min_offset,
                frameno,
                ..
            } = state.regs[base as usize]
            else {
                continue;
            };
            let entry = frame_subprog_entry(state, frameno, insns).ok_or_else(|| {
                VerificationFailure::new(pc, "unable to resolve stack pointer's owning frame")
            })?;
            let idx = subprogs
                .iter()
                .position(|&start| start == entry)
                .ok_or_else(|| {
                    VerificationFailure::new(pc, "stack pointer frame is not a subprogram")
                })?;
            let effective = min_offset as i64 + offset as i64;
            let use_bytes = (-effective + size as i64).max(0) as usize;
            depth[idx] = depth[idx].max(use_bytes.div_ceil(8) * 8);
        }
    }
    check_stack_call_chains(insns, subprogs, &depth)
}

/// DFS visit state: NotVisited → Discovering → Explored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VisitState {
    NotVisited,
    Discovering,
    Explored,
}

/// Process one instruction: verify branch/fall-through boundaries and
/// return the list of successor instruction indices.
pub(crate) fn visit_insn(
    idx: u32,
    insns: &[BpfInsn],
    subprogs: &[u32],
) -> Result<Vec<u32>, VerificationFailure> {
    let insn_cnt = insns.len() as u32;
    let (start, end) = find_subprog_range(idx, subprogs, insn_cnt);

    let nexts = match &insns[idx as usize] {
        // the main program's exit is terminal; a subprogram's exit
        // returns to every call site + 1 (#100). unwind_exit returns to
        // the caller the same way, with the unwind bit set (#169).
        BpfInsn::Exit | BpfInsn::UnwindExit => {
            if start == 0 {
                vec![]
            } else {
                let mut returns = Vec::new();
                for (pc, insn) in insns.iter().enumerate() {
                    if let BpfInsn::CallSub { offset } = insn
                        && call_target(pc as u32, *offset) == start as i64
                    {
                        returns.push(pc as u32 + 1);
                    }
                }
                returns
            }
        }
        // unconditional jump — no fall-through
        BpfInsn::Jmp { offset } => {
            // BPF branch target is PC-relative to the next insn: idx + 1 + offset
            let target = (idx as i32 + 1 + *offset as i32) as u32;
            if target < start || target >= end {
                return Err(VerificationFailure::new(
                    idx,
                    format!(
                        "jump target {} crosses subprogram boundary [{}, {})",
                        target, start, end
                    ),
                ));
            }
            check_ldimm64_target(idx, target, insns)?;
            vec![target]
        }
        // conditional branches — branch target + fall-through
        BpfInsn::Jeq { offset, .. }
        | BpfInsn::Jne { offset, .. }
        | BpfInsn::Jgt { offset, .. }
        | BpfInsn::Jge { offset, .. }
        | BpfInsn::Jlt { offset, .. }
        | BpfInsn::Jle { offset, .. }
        | BpfInsn::Jsgt { offset, .. }
        | BpfInsn::Jsge { offset, .. }
        | BpfInsn::Jslt { offset, .. }
        | BpfInsn::Jsle { offset, .. }
        | BpfInsn::JeqImm { offset, .. }
        | BpfInsn::JneImm { offset, .. }
        | BpfInsn::JgtImm { offset, .. }
        | BpfInsn::JgeImm { offset, .. }
        | BpfInsn::JltImm { offset, .. }
        | BpfInsn::JleImm { offset, .. }
        | BpfInsn::JsgtImm { offset, .. }
        | BpfInsn::JsgeImm { offset, .. }
        | BpfInsn::JsltImm { offset, .. }
        | BpfInsn::JsleImm { offset, .. }
        | BpfInsn::Jset { offset, .. }
        | BpfInsn::JsetImm { offset, .. }
        | BpfInsn::Jmp32 { offset, .. }
        | BpfInsn::UnwindGoto { offset } => {
            // BPF branch target is PC-relative to the next insn: idx + 1 + offset
            let target = (idx as i32 + 1 + *offset as i32) as u32;
            if target < start || target >= end {
                return Err(VerificationFailure::new(
                    idx,
                    format!(
                        "branch target {} crosses subprogram boundary [{}, {})",
                        target, start, end
                    ),
                ));
            }
            check_ldimm64_target(idx, target, insns)?;
            vec![target, idx + 1]
        }
        // helper calls (imm = helper id, kernel convention) fall
        // straight through
        BpfInsn::Call { .. } => vec![idx + 1],
        // BPF-to-BPF calls: the target must be a subprogram entry
        // (#100); the call itself falls into the callee. The main
        // program is not callable: the kernel's mark_recursive_subprogs
        // rejects a pseudo call naming it ("recursive call of the main
        // program").
        BpfInsn::CallSub { offset } => {
            let target = call_target(idx, *offset);
            if target < 0 || target as usize >= insns.len() || !subprogs.contains(&(target as u32))
            {
                return Err(VerificationFailure::new(
                    idx,
                    format!(
                        "call target {} is not a subprogram entry {:?}",
                        target, subprogs
                    ),
                ));
            }
            if target == 0 {
                return Err(VerificationFailure::new(
                    idx,
                    "recursive call of the main program",
                ));
            }
            vec![target as u32]
        }
        // BPF_PSEUDO_FUNC: the ldimm64 references a static subprogram.
        // The kernel's cfg visits it as a call-like insn (fall-through
        // plus an edge to the callee, visit_func_call_insn), so the
        // callback body is reachable; check_ld_imm rejects a callback
        // that names the main program ("callback function cannot be the
        // main program"). Its BTF func_info / static-linkage checks are
        // not modelled here (there is no BTF).
        BpfInsn::LdPseudoFunc { offset, .. } => {
            let target = call_target(idx, *offset);
            if target < 0 || target as usize >= insns.len() || !subprogs.contains(&(target as u32))
            {
                return Err(VerificationFailure::new(
                    idx,
                    format!(
                        "callback target {} is not a subprogram entry {:?}",
                        target, subprogs
                    ),
                ));
            }
            let target = target as u32;
            if target == 0 {
                return Err(VerificationFailure::new(
                    idx,
                    "callback function cannot be the main program",
                ));
            }
            check_ldimm64_target(idx, target, insns)?;
            vec![target, idx + 1]
        }
        // everything else — straight-line fall-through
        _ => vec![idx + 1],
    };

    // prevent fall-through out of the current subprogram
    if nexts.contains(&(idx + 1)) && idx + 1 >= end {
        return Err(VerificationFailure::new(
            idx,
            format!("falls through out of subprogram [{}, {})", start, end),
        ));
    }

    Ok(nexts)
}

/// Reject branch targets that land on the second slot of an ldimm64
/// (kernel: "jump into the middle of ldimm64 insn", #89).
fn check_ldimm64_target(
    idx: u32,
    target: u32,
    insns: &[BpfInsn],
) -> Result<(), VerificationFailure> {
    if matches!(
        insns.get(target as usize),
        Some(BpfInsn::LdImm64Second { .. })
    ) {
        return Err(VerificationFailure::new(
            idx,
            format!(
                "jump target {} lands in the middle of an ldimm64 instruction",
                target
            ),
        ));
    }
    Ok(())
}

/// A placement violation of an unwind pseudo instruction (#169),
/// mirroring the kernel's `check_unwind_insns` messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UnwindPlacementViolation {
    /// `unwind_goto` does not follow a call that can unwind.
    GotoNotAfterCall { pc: u32 },
    /// A branch or subprogram call targets the `unwind_goto` itself.
    JumpToGoto { pc: u32 },
}

impl UnwindPlacementViolation {
    pub(crate) fn pc(self) -> u32 {
        match self {
            Self::GotoNotAfterCall { pc } | Self::JumpToGoto { pc } => pc,
        }
    }

    pub(crate) fn message(self) -> String {
        match self {
            Self::GotoNotAfterCall { pc } => format!(
                "unwind_goto at insn {} doesn't follow a call of a subprog or of a helper with a callback",
                pc
            ),
            Self::JumpToGoto { pc } => format!("jump to unwind_goto at insn {}", pc),
        }
    }
}

/// A call site that can unwind (#169): a BPF-to-BPF call, or a
/// sync-callback helper that the kernel gives an unwind label. Callx
/// has no decoder support yet; callback helpers are left to the
/// existing unknown-helper surface-gap path.
fn is_unwind_call_site(insn: &BpfInsn) -> bool {
    matches!(insn, BpfInsn::CallSub { .. })
        || matches!(
            insn,
            BpfInsn::Call { imm } if matches!(*imm, 164 | 180 | 181 | 209)
        )
}

/// The PC-relative offset of a branch instruction (including the
/// `unwind_goto` pseudo jump). `CallSub` carries its offset as `i32`
/// and is handled separately.
fn jump_offset(insn: &BpfInsn) -> Option<i16> {
    match insn {
        BpfInsn::Jmp { offset }
        | BpfInsn::UnwindGoto { offset }
        | BpfInsn::Jeq { offset, .. }
        | BpfInsn::Jne { offset, .. }
        | BpfInsn::Jgt { offset, .. }
        | BpfInsn::Jge { offset, .. }
        | BpfInsn::Jlt { offset, .. }
        | BpfInsn::Jle { offset, .. }
        | BpfInsn::Jsgt { offset, .. }
        | BpfInsn::Jsge { offset, .. }
        | BpfInsn::Jslt { offset, .. }
        | BpfInsn::Jsle { offset, .. }
        | BpfInsn::JeqImm { offset, .. }
        | BpfInsn::JneImm { offset, .. }
        | BpfInsn::JgtImm { offset, .. }
        | BpfInsn::JgeImm { offset, .. }
        | BpfInsn::JltImm { offset, .. }
        | BpfInsn::JleImm { offset, .. }
        | BpfInsn::JsgtImm { offset, .. }
        | BpfInsn::JsgeImm { offset, .. }
        | BpfInsn::JsltImm { offset, .. }
        | BpfInsn::JsleImm { offset, .. }
        | BpfInsn::Jset { offset, .. }
        | BpfInsn::JsetImm { offset, .. }
        | BpfInsn::Jmp32 { offset, .. } => Some(*offset),
        _ => None,
    }
}

pub(crate) fn unwind_placement_violation(insns: &[BpfInsn]) -> Option<UnwindPlacementViolation> {
    let len = insns.len() as i64;
    let mut targets: Vec<u32> = Vec::new();
    for (pc, insn) in insns.iter().enumerate() {
        let target = match insn {
            BpfInsn::CallSub { offset } | BpfInsn::LdPseudoFunc { offset, .. } => {
                Some(pc as i64 + 1 + *offset as i64)
            }
            _ => jump_offset(insn).map(|off| pc as i64 + 1 + off as i64),
        };
        if let Some(target) = target
            && (0..len).contains(&target)
        {
            targets.push(target as u32);
        }
    }
    for (pc, insn) in insns.iter().enumerate() {
        if !matches!(insn, BpfInsn::UnwindGoto { .. }) {
            continue;
        }
        let follows_call = pc > 0 && is_unwind_call_site(&insns[pc - 1]);
        if !follows_call {
            return Some(UnwindPlacementViolation::GotoNotAfterCall { pc: pc as u32 });
        }
        if targets.contains(&(pc as u32)) {
            return Some(UnwindPlacementViolation::JumpToGoto { pc: pc as u32 });
        }
    }
    None
}

/// The kernel's `check_unwind_insns` placement rules (#169):
/// `unwind_goto` must immediately follow a call that can unwind and no
/// branch or call may target it. `unwind_exit` has no placement rule
/// here: in a subprogram it unwinds to the caller, and in the main
/// program it behaves like an ordinary exit.
pub fn check_unwind_placement(insns: &[BpfInsn]) -> Result<(), VerificationFailure> {
    if let Some(violation) = unwind_placement_violation(insns) {
        return Err(VerificationFailure::new(
            violation.pc(),
            violation.message(),
        ));
    }
    Ok(())
}

/// Check the control flow graph with an iterative DFS:
/// - every instruction must be reachable from the entry (insn 0)
/// - branches must stay within their subprogram
/// - no instruction may fall through into another subprogram
/// - back edges (loops) are allowed — bounded-loop support (#46) moves
///   the termination reasoning into the path exploration, which tracks
///   loop convergence and a re-entry budget
///
/// The stack holds (insn_idx, next_child) pairs so the DFS mimics recursion:
/// a node stays "Discovering" (gray) until all of its children are fully
/// explored, so an edge to a gray node is exactly a back edge. Returns the
/// loop heads (the targets of back edges) for the path exploration.
pub fn check_cfg(insns: &[BpfInsn], subprogs: &[u32]) -> Result<Vec<u32>, VerificationFailure> {
    let insn_cnt = insns.len();

    // every subprogram must end with EXIT or an unconditional jump
    // (kernel check_cfg: "last insn is not an exit or jmp"). Both have no
    // fall-through, so the program cannot run off the end; a trailing JMP
    // to an exit is valid and the kernel accepts it.
    if insns.is_empty() {
        return Err(VerificationFailure::new(0, "empty program"));
    }
    for (i, &start) in subprogs.iter().enumerate() {
        let end = subprogs.get(i + 1).copied().unwrap_or(insn_cnt as u32);
        if !matches!(
            insns[(end - 1) as usize],
            BpfInsn::Exit | BpfInsn::UnwindExit | BpfInsn::Jmp { .. }
        ) {
            return Err(VerificationFailure::new(
                end - 1,
                format!(
                    "subprogram [{}..{}) does not end with exit or jmp",
                    start, end
                ),
            ));
        }
    }

    let mut state = vec![VisitState::NotVisited; insn_cnt];
    let mut stack: Vec<(u32, usize)> = vec![(0, 0)];
    let mut loop_heads = Vec::new();
    state[0] = VisitState::Discovering;

    while let Some((idx, child)) = stack.pop() {
        let nexts = visit_insn(idx, insns, subprogs)?;

        if child < nexts.len() {
            // process the next child; the node itself stays Discovering
            stack.push((idx, child + 1));
            let nxt = nexts[child];
            match state[nxt as usize] {
                VisitState::NotVisited => {
                    state[nxt as usize] = VisitState::Discovering;
                    stack.push((nxt, 0));
                }
                // edge to a node still being explored = back edge = loop:
                // its target is a loop head that the path exploration
                // must bound (#46)
                VisitState::Discovering => {
                    if !loop_heads.contains(&nxt) {
                        loop_heads.push(nxt);
                    }
                }
                VisitState::Explored => {}
            }
        } else {
            // all children explored — mark the node finished
            state[idx as usize] = VisitState::Explored;
        }
    }

    // any instruction left NotVisited is unreachable dead code
    for (i, s) in state.iter().enumerate() {
        if *s == VisitState::NotVisited {
            return Err(VerificationFailure::new(
                i as u32,
                "unreachable instruction",
            ));
        }
    }

    Ok(loop_heads)
}

// ── Unit tests ────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::insn::*;

    #[test]
    fn add_subprog_no_calls() {
        let insns = vec![BpfInsn::MovImm { dst: 0, imm: 1 }, BpfInsn::Exit];
        let subprogs = add_subprog(&insns).unwrap();
        assert_eq!(subprogs, vec![0]);
    }

    #[test]
    fn add_subprog_single_subprogram() {
        // BPF_PSEUDO_CALL is rejected at decode time, so every program
        // is one subprogram — calls (helper ids) never add entries
        let insns = vec![
            BpfInsn::Call { imm: 4 },
            BpfInsn::Call { imm: 2 },
            BpfInsn::Exit,
        ];
        let subprogs = add_subprog(&insns).unwrap();
        assert_eq!(subprogs, vec![0]);
    }

    #[test]
    fn add_subprog_rejects_i32_max_call_offset_without_overflow() {
        // bpf-next selftest calls-50: a valid subprogram call followed by a
        // call whose imm is i32::MAX. pc + 1 + imm overflows i32 in debug;
        // the kernel rejects this ("invalid destination"), so must we.
        let insns = vec![
            BpfInsn::CallSub { offset: 1 },
            BpfInsn::Exit,
            BpfInsn::CallSub { offset: i32::MAX },
            BpfInsn::Exit,
        ];
        let err = add_subprog(&insns).unwrap_err();
        assert!(
            err.message.contains("out of the program"),
            "unexpected message {:?}",
            err.message
        );
    }

    #[test]
    fn add_subprog_rejects_i32_min_call_offset_without_overflow() {
        let insns = vec![BpfInsn::CallSub { offset: i32::MIN }, BpfInsn::Exit];
        let err = add_subprog(&insns).unwrap_err();
        assert!(
            err.message.contains("out of the program"),
            "unexpected message {:?}",
            err.message
        );
    }

    #[test]
    fn add_subprog_resolves_call_offsets_beyond_i16() {
        // A subprogram 39999 instructions away is valid for the kernel (the
        // call offset is an i32 in imm); the target must not be truncated
        // through an i16.
        let n = 40000usize;
        let mut insns = vec![BpfInsn::Exit; n];
        insns[0] = BpfInsn::CallSub {
            offset: (n as i32) - 2,
        };
        let subprogs = add_subprog(&insns).unwrap();
        assert_eq!(subprogs, vec![0, (n - 1) as u32]);
    }

    // ── find_subprog_range ───────────────────────────────────────────────────

    #[test]
    fn recursive_subprogram_call_is_rejected_even_on_dead_branch() {
        let insns = vec![
            BpfInsn::CallSub { offset: 1 },
            BpfInsn::Exit,
            BpfInsn::MovImm { dst: 1, imm: 0 },
            BpfInsn::JeqImm {
                dst: 1,
                imm: 1,
                offset: 1,
            },
            BpfInsn::Jmp { offset: 1 },
            BpfInsn::CallSub { offset: -4 },
            BpfInsn::Exit,
        ];
        let subprogs = add_subprog(&insns).unwrap();

        assert!(
            check_combined_stack_depth(&insns, &subprogs)
                .unwrap_err()
                .message
                .contains("recursive")
        );
    }

    #[test]
    fn find_subprog_range_first() {
        let subprogs = [0, 5, 10];
        assert_eq!(find_subprog_range(3, &subprogs, 12), (0, 5));
    }

    #[test]
    fn find_subprog_range_middle() {
        let subprogs = [0, 5, 10];
        assert_eq!(find_subprog_range(7, &subprogs, 12), (5, 10));
    }

    #[test]
    fn find_subprog_range_last() {
        let subprogs = [0, 5, 10];
        assert_eq!(find_subprog_range(11, &subprogs, 12), (10, 12));
    }

    #[test]
    fn find_subprog_range_at_boundary() {
        let subprogs = [0, 5, 10];
        // an insn at a subprog entry belongs to the subprog that starts there
        assert_eq!(find_subprog_range(5, &subprogs, 12), (5, 10));
    }

    // ── direct_stack_depths (#223) ───────────────────────────────────────────

    #[test]
    fn direct_stack_depths_i16_min_offset_does_not_overflow() {
        // `ldx r0, [r10-32768]; exit`: the offset is i16::MIN, so negating
        // it as an i16 overflows — debug panics, release wraps to -32768
        // and wrongly reports zero stack use (#223). The negation must be
        // done in i64: (-(-32768) + 8) = 32776 bytes, rounded to 8.
        let insns = vec![
            BpfInsn::LdMem {
                dst: 0,
                base: 10,
                offset: i16::MIN,
                size: MemSize::DW,
                sign_extend: false,
            },
            BpfInsn::Exit,
        ];
        assert_eq!(direct_stack_depths(&insns, &[0]), vec![32776]);
    }

    #[test]
    fn direct_stack_depths_positive_offset_is_zero_use() {
        // the same access above the frame pointer (`r10 + 32767`) uses no
        // stack: the max(0) floor still applies after the widening
        let insns = vec![
            BpfInsn::StMem {
                src: 0,
                base: 10,
                offset: i16::MAX,
                size: MemSize::DW,
            },
            BpfInsn::Exit,
        ];
        assert_eq!(direct_stack_depths(&insns, &[0]), vec![0]);
    }

    #[test]
    fn direct_stack_depths_frame_top_access() {
        // `stx [r10-8] = imm`: unchanged ordinary accounting — the
        // conservative offset + access size (8 + 8, rounded to 8)
        let insns = vec![
            BpfInsn::StMemImm {
                base: 10,
                offset: -8,
                size: MemSize::DW,
                imm: 1,
            },
            BpfInsn::Exit,
        ];
        assert_eq!(direct_stack_depths(&insns, &[0]), vec![16]);
    }

    // ── visit_insn ───────────────────────────────────────────────────────────

    #[test]
    fn visit_insn_exit() {
        let insns = vec![BpfInsn::Exit];
        let nexts = visit_insn(0, &insns, &[0]).unwrap();
        assert!(nexts.is_empty());
    }

    #[test]
    fn visit_insn_jmp() {
        // target = idx + 1 + offset = 0 + 1 + 2 = 3
        let insns = vec![
            BpfInsn::Jmp { offset: 2 },
            BpfInsn::Exit,
            BpfInsn::Exit,
            BpfInsn::Exit,
        ];
        let nexts = visit_insn(0, &insns, &[0]).unwrap();
        assert_eq!(nexts, vec![3]);
    }

    #[test]
    fn visit_insn_jmp_crosses_boundary() {
        // subprog [0, 2): target 0 + 1 + 2 = 3 is out of range
        let insns = vec![
            BpfInsn::Jmp { offset: 2 },
            BpfInsn::Exit,
            BpfInsn::Exit,
            BpfInsn::Exit,
        ];
        assert!(visit_insn(0, &insns, &[0, 2]).is_err());
    }

    #[test]
    fn visit_insn_cond_branch() {
        // Jeq: branch target 0 + 1 + 1 = 2, fall-through 1
        let insns = vec![
            BpfInsn::Jeq {
                dst: 1,
                src: 2,
                offset: 1,
            },
            BpfInsn::Exit,
            BpfInsn::Exit,
        ];
        let nexts = visit_insn(0, &insns, &[0]).unwrap();
        assert_eq!(nexts, vec![2, 1]);
    }

    #[test]
    fn visit_insn_call() {
        // a helper call (imm = helper id) falls straight through
        let insns = vec![BpfInsn::Call { imm: 2 }, BpfInsn::Exit, BpfInsn::Exit];
        let nexts = visit_insn(0, &insns, &[0]).unwrap();
        assert_eq!(nexts, vec![1]);
    }

    #[test]
    fn visit_insn_alu_fallthrough() {
        let insns = vec![BpfInsn::AddImm { dst: 0, imm: 1 }, BpfInsn::Exit];
        let nexts = visit_insn(0, &insns, &[0]).unwrap();
        assert_eq!(nexts, vec![1]);
    }

    #[test]
    fn visit_insn_fallthrough_crosses_boundary() {
        // insn 1 is the last insn of subprog [0, 2): fall-through 2 crosses
        let insns = vec![
            BpfInsn::Call { imm: 2 },
            BpfInsn::MovImm { dst: 0, imm: 1 },
            BpfInsn::Exit,
            BpfInsn::Exit,
        ];
        assert!(visit_insn(1, &insns, &[0, 2]).is_err());
    }

    #[test]
    fn visit_insn_error_carries_insn_idx() {
        // subprog [0, 2): target 0 + 1 + 2 = 3 is out of range → err at insn 0
        let insns = vec![
            BpfInsn::Jmp { offset: 2 },
            BpfInsn::Exit,
            BpfInsn::Exit,
            BpfInsn::Exit,
        ];
        let err = visit_insn(0, &insns, &[0, 2]).unwrap_err();
        assert_eq!(err.insn_idx, 0);
        assert!(err.message.contains("jump target 3"));
    }

    // ── check_cfg ────────────────────────────────────────────────────────────

    #[test]
    fn check_cfg_valid_simple() {
        let insns = vec![BpfInsn::MovImm { dst: 0, imm: 1 }, BpfInsn::Exit];
        assert!(check_cfg(&insns, &[0]).is_ok());
    }

    #[test]
    fn check_cfg_valid_with_helper_call() {
        // helper calls fall through; the whole program is one subprogram
        let insns = vec![
            BpfInsn::Call { imm: 2 },
            BpfInsn::MovImm { dst: 0, imm: 1 },
            BpfInsn::Exit,
        ];
        assert!(check_cfg(&insns, &[0]).is_ok());
    }

    #[test]
    fn check_cfg_ldimm64_pairs_are_transparent() {
        // an ldimm64 pair (instruction + second-slot marker) falls
        // through normally; a branch may target the instruction but
        // never the marker (#89)
        let insns = vec![
            BpfInsn::LdImm64 { dst: 0, imm: 7 },
            BpfInsn::LdImm64Second { imm_hi: 0 },
            BpfInsn::MovImm { dst: 0, imm: 1 },
            BpfInsn::Exit,
        ];
        assert!(check_cfg(&insns, &[0]).is_ok());
        // a branch into the marker is rejected
        let insns = vec![
            BpfInsn::Jmp { offset: 1 }, // target = 2 (the marker)
            BpfInsn::LdImm64 { dst: 0, imm: 7 },
            BpfInsn::LdImm64Second { imm_hi: 0 },
            BpfInsn::MovImm { dst: 0, imm: 1 },
            BpfInsn::Exit,
        ];
        let err = check_cfg(&insns, &[0]).unwrap_err();
        assert!(
            err.message.contains("middle of an ldimm64"),
            "{}",
            err.message
        );
    }

    #[test]
    fn check_cfg_unreachable_insn() {
        // Jmp offset 1 skips insn 1 (target = 0 + 1 + 1 = 2)
        let insns = vec![
            BpfInsn::Jmp { offset: 1 },
            BpfInsn::MovImm { dst: 0, imm: 1 }, // unreachable
            BpfInsn::Exit,
        ];
        assert!(check_cfg(&insns, &[0]).is_err());
    }

    #[test]
    fn check_cfg_back_edge_allowed() {
        // Jeq R1==R1, offset -1 → jump to itself (target = 0 + 1 - 1 = 0):
        // back edges are allowed (#46); the target is reported as a loop
        // head and the exit stays reachable
        let insns = vec![
            BpfInsn::Jeq {
                dst: 1,
                src: 1,
                offset: -1,
            },
            BpfInsn::Exit,
        ];
        let loop_heads = check_cfg(&insns, &[0]).unwrap();
        assert_eq!(loop_heads, vec![0]);
    }

    #[test]
    fn check_cfg_multi_insn_loop_allowed() {
        // 0: jmp +0 → 1            (target = 0 + 1 + 0 = 1)
        // 1: jeq r1, r1, -2 → 0    (target = 1 + 1 - 2 = 0) — back edge
        // 2: exit                  (reachable via the fall-through)
        let insns = vec![
            BpfInsn::Jmp { offset: 0 },
            BpfInsn::Jeq {
                dst: 1,
                src: 1,
                offset: -2,
            },
            BpfInsn::Exit,
        ];
        let loop_heads = check_cfg(&insns, &[0]).unwrap();
        assert_eq!(loop_heads, vec![0]);
    }

    #[test]
    fn check_cfg_subprogram_must_end_with_exit_or_jmp() {
        // the kernel accepts a trailing unconditional jump (check_cfg:
        // "last insn is not an exit or jmp"); a fall-through end is
        // rejected
        let ok = vec![
            BpfInsn::MovImm { dst: 0, imm: 0 },
            BpfInsn::Jmp { offset: 1 }, // forward to the jmp below
            BpfInsn::Exit,
            BpfInsn::Jmp { offset: -2 }, // trailing jmp to the exit at insn 2
        ];
        assert!(check_cfg(&ok, &[0]).is_ok());

        let bad = vec![
            BpfInsn::MovImm { dst: 0, imm: 0 },
            BpfInsn::Jmp { offset: -2 },
            BpfInsn::MovImm { dst: 0, imm: 1 }, // falls through the end
        ];
        let err = check_cfg(&bad, &[0]).unwrap_err();
        assert!(
            err.message.contains("does not end with exit or jmp"),
            "{}",
            err.message
        );
    }

    #[test]
    fn check_cfg_loop_head_detection() {
        // a counter loop: 0: r1 = 0; 1: r1 += 1; 2: jlt r1, r2, -2 → 1;
        // 3: exit — the back edge targets pc 1
        let insns = vec![
            BpfInsn::MovImm { dst: 1, imm: 0 },
            BpfInsn::AddImm { dst: 1, imm: 1 },
            BpfInsn::Jlt {
                dst: 1,
                src: 2,
                offset: -2,
            },
            BpfInsn::Exit,
        ];
        let loop_heads = check_cfg(&insns, &[0]).unwrap();
        assert_eq!(loop_heads, vec![1]);
        // a program without loops reports no loop heads
        let insns = vec![BpfInsn::MovImm { dst: 0, imm: 1 }, BpfInsn::Exit];
        let loop_heads = check_cfg(&insns, &[0]).unwrap();
        assert!(loop_heads.is_empty());
    }

    #[test]
    fn check_cfg_valid_with_join() {
        // if/else join, no loop:
        // 0: jeq r1,r2,+1 → 2    (target = 0 + 1 + 1 = 2)
        // 1: jmp +1 → 3          (target = 1 + 1 + 1 = 3)
        // 2: r0 = 1 → falls to 3
        // 3: exit
        let insns = vec![
            BpfInsn::Jeq {
                dst: 1,
                src: 2,
                offset: 1,
            },
            BpfInsn::Jmp { offset: 1 },
            BpfInsn::MovImm { dst: 0, imm: 1 },
            BpfInsn::Exit,
        ];
        assert!(check_cfg(&insns, &[0]).is_ok());
    }

    #[test]
    fn check_cfg_error_carries_insn_idx() {
        // Jmp offset 1 skips insn 1 (target = 0 + 1 + 1 = 2) → err at insn 1
        let insns = vec![
            BpfInsn::Jmp { offset: 1 },
            BpfInsn::MovImm { dst: 0, imm: 1 }, // unreachable
            BpfInsn::Exit,
        ];
        let err = check_cfg(&insns, &[0]).unwrap_err();
        assert_eq!(err.insn_idx, 1);
        assert!(err.message.contains("unreachable"));
    }

    // ── unwind_goto / unwind_exit (#169) ─────────────────────────────────────

    #[test]
    fn visit_insn_unwind_goto_has_target_and_fallthrough() {
        let insns = vec![
            BpfInsn::UnwindGoto { offset: 1 },
            BpfInsn::Exit,
            BpfInsn::Exit,
        ];
        let nexts = visit_insn(0, &insns, &[0]).unwrap();
        assert_eq!(nexts, vec![2, 1]);
    }

    #[test]
    fn visit_insn_unwind_exit_returns_to_call_site() {
        // 0: call sub @3; 1: unwind_goto ...; 2: exit; 3: unwind_exit
        let insns = vec![
            BpfInsn::CallSub { offset: 2 },
            BpfInsn::UnwindGoto { offset: 0 },
            BpfInsn::Exit,
            BpfInsn::UnwindExit,
        ];
        let nexts = visit_insn(3, &insns, &[0, 3]).unwrap();
        assert_eq!(nexts, vec![1]);
        assert!(check_cfg(&insns, &[0, 3]).is_ok());
    }

    #[test]
    fn check_unwind_placement_valid_call_site() {
        let insns = vec![
            BpfInsn::CallSub { offset: 3 },
            BpfInsn::UnwindGoto { offset: 1 },
            BpfInsn::Exit,
            BpfInsn::Exit,
            BpfInsn::UnwindExit,
        ];
        assert!(check_unwind_placement(&insns).is_ok());
    }

    #[test]
    fn check_unwind_placement_rejects_non_call_predecessor() {
        // unwind_goto at insn 1 follows a mov, not a call
        let insns = vec![
            BpfInsn::MovImm { dst: 0, imm: 0 },
            BpfInsn::UnwindGoto { offset: 0 },
            BpfInsn::Exit,
        ];
        let err = check_unwind_placement(&insns).unwrap_err();
        assert_eq!(err.insn_idx, 1);
        assert_eq!(
            err.message,
            "unwind_goto at insn 1 doesn't follow a call of a subprog or of a helper with a callback"
        );
        // the first instruction has no predecessor at all
        let insns = vec![BpfInsn::UnwindGoto { offset: 0 }, BpfInsn::Exit];
        let err = check_unwind_placement(&insns).unwrap_err();
        assert!(err.message.starts_with("unwind_goto at insn 0"));
    }

    #[test]
    fn check_unwind_placement_rejects_jump_to_unwind_goto() {
        let insns = vec![
            BpfInsn::Jmp { offset: 1 },        // target = 2
            BpfInsn::CallSub { offset: 1 },    // target = 3
            BpfInsn::UnwindGoto { offset: 0 }, // target = 3
            BpfInsn::Exit,
            BpfInsn::UnwindExit,
        ];
        let err = check_unwind_placement(&insns).unwrap_err();
        assert_eq!(err.insn_idx, 2);
        assert_eq!(err.message, "jump to unwind_goto at insn 2");
        // a subprog call target also counts as a jump target
        let insns = vec![
            BpfInsn::CallSub { offset: 2 }, // target = 3
            BpfInsn::Exit,
            BpfInsn::CallSub { offset: 0 }, // target = 3
            BpfInsn::UnwindGoto { offset: 0 },
            BpfInsn::UnwindExit,
        ];
        let err = check_unwind_placement(&insns).unwrap_err();
        assert_eq!(err.message, "jump to unwind_goto at insn 3");
    }

    #[test]
    fn check_unwind_placement_allows_callback_helper_site() {
        // bpf_loop (181) has an unwind label in the kernel; the
        // callback surface itself remains a model gap downstream.
        let insns = vec![
            BpfInsn::Call { imm: 181 },
            BpfInsn::UnwindGoto { offset: 0 },
            BpfInsn::Exit,
        ];
        assert!(check_unwind_placement(&insns).is_ok());
    }

    // ── BPF_PSEUDO_FUNC (#189) ───────────────────────────────────────────────

    #[test]
    fn add_subprog_collects_pseudo_func_targets() {
        // kernel add_subprogs scans bpf_pseudo_func as well as
        // bpf_pseudo_call: the callback body is a subprogram entry
        let insns = vec![
            BpfInsn::LdPseudoFunc { dst: 2, offset: 2 }, // target = 3
            BpfInsn::LdImm64Second { imm_hi: 0 },
            BpfInsn::Exit,
            BpfInsn::MovImm { dst: 0, imm: 1 },
            BpfInsn::Exit,
        ];
        assert_eq!(add_subprog(&insns).unwrap(), vec![0, 3]);
        // an out-of-program callback target is rejected
        let insns = vec![
            BpfInsn::LdPseudoFunc { dst: 2, offset: 10 },
            BpfInsn::LdImm64Second { imm_hi: 0 },
            BpfInsn::Exit,
        ];
        let err = add_subprog(&insns).unwrap_err();
        assert!(
            err.message.contains("out of the program"),
            "{}",
            err.message
        );
    }

    #[test]
    fn visit_insn_pseudo_func_has_target_and_fallthrough() {
        let insns = vec![
            BpfInsn::LdPseudoFunc { dst: 2, offset: 2 }, // target = 3
            BpfInsn::LdImm64Second { imm_hi: 0 },
            BpfInsn::Exit,
            BpfInsn::MovImm { dst: 0, imm: 1 },
            BpfInsn::Exit,
        ];
        let nexts = visit_insn(0, &insns, &[0, 3]).unwrap();
        assert_eq!(nexts, vec![3, 1]);
        assert!(check_cfg(&insns, &[0, 3]).is_ok());
    }

    #[test]
    fn visit_insn_rejects_callback_of_the_main_program() {
        // kernel check_ld_imm: "callback function cannot be the main
        // program" (pseudo_func__000)
        let insns = vec![
            BpfInsn::LdPseudoFunc { dst: 2, offset: -1 }, // target = 0 (main)
            BpfInsn::LdImm64Second { imm_hi: 0 },
            BpfInsn::Exit,
        ];
        let err = visit_insn(0, &insns, &[0]).unwrap_err();
        assert_eq!(err.message, "callback function cannot be the main program");
        let err = check_cfg(&insns, &[0]).unwrap_err();
        assert_eq!(err.message, "callback function cannot be the main program");
    }

    #[test]
    fn visit_insn_rejects_call_of_the_main_program() {
        // kernel mark_recursive_subprogs: a BPF_PSEUDO_CALL naming the
        // main program is "recursive call of the main program"
        // (calls__025: a callback subprog calls back into main)
        let insns = vec![
            BpfInsn::LdPseudoFunc { dst: 2, offset: 2 }, // target = 3
            BpfInsn::LdImm64Second { imm_hi: 0 },
            BpfInsn::Exit,
            BpfInsn::CallSub { offset: -4 }, // target = 0 (main)
            BpfInsn::Exit,
        ];
        let err = visit_insn(3, &insns, &[0, 3]).unwrap_err();
        assert_eq!(err.message, "recursive call of the main program");
        let err = check_cfg(&insns, &[0, 3]).unwrap_err();
        assert_eq!(err.message, "recursive call of the main program");
    }

    #[test]
    fn check_combined_stack_depth_names_main_recursion() {
        let insns = vec![
            BpfInsn::CallSub { offset: -1 }, // target = 0 (main)
            BpfInsn::Exit,
        ];
        let subprogs = add_subprog(&insns).unwrap();
        assert_eq!(subprogs, vec![0]);
        let err = check_combined_stack_depth(&insns, &subprogs).unwrap_err();
        assert_eq!(err.message, "recursive call of the main program");
    }
}
