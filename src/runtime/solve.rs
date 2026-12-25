// ── Concolic/SMT runtime input solving ──────────────────────────────────────
#![cfg_attr(not(feature = "smt"), allow(unused_variables, dead_code))]
//!
//! Collects symbolic expressions over runtime input channels during concrete
//! execution (ctx/packet/map bytes, helper scalar and decision channels) and
//! solves flipped branch constraints with z3 when the `smt` feature is
//! enabled. Without z3 (or when a formula cannot be encoded) the same
//! [`PathTrace`] still carries branch metadata and input dependencies for the
//! deterministic algebraic fallback in `input.rs`.

use std::collections::{BTreeMap, BTreeSet};

#[cfg(feature = "smt")]
use super::BranchOp;
use super::{
    BranchConstraint, InputVar, MAX_INPUT_CTX_LEN, MAX_INPUT_MAP_VALUE_LEN, MAX_INPUT_PACKET_LEN,
    Origin, RuntimeConfig, RuntimeInput, TraceSummary,
};
use crate::exec::{AluOp, AluWidth};
use crate::state::NUM_REGS;

#[cfg(feature = "smt")]
use z3::ast::{BV, Bool};
#[cfg(feature = "smt")]
use z3::{SatResult, Solver};

/// Maximum recorded branch constraints per execution (bounds loops).
pub(crate) const MAX_BRANCHES: usize = 2048;

/// A symbolic 64-bit bitvector value plus the runtime input variables it
/// depends on. `bv` is absent when the expression could not be encoded (for
/// example after an unsupported operator); `deps` is still propagated.
#[derive(Clone)]
pub(crate) struct SymVal {
    pub deps: BTreeSet<InputVar>,
    #[cfg(feature = "smt")]
    pub bv: Option<BV>,
}

impl SymVal {
    pub(crate) fn unknown() -> Self {
        Self {
            deps: BTreeSet::new(),
            #[cfg(feature = "smt")]
            bv: None,
        }
    }

    pub(crate) fn constant(value: u64) -> Self {
        Self {
            deps: BTreeSet::new(),
            #[cfg(feature = "smt")]
            bv: Some(BV::from_u64(value, 64)),
        }
    }

    #[cfg(not(feature = "smt"))]
    pub(crate) fn deps_only(deps: BTreeSet<InputVar>) -> Self {
        Self { deps }
    }
}

struct SymBranch {
    meta: BranchConstraint,
    #[cfg(feature = "smt")]
    cond_true: Option<Bool>,
}

/// Symbolic path trace of one concrete execution.
pub(crate) struct PathTrace {
    branches: Vec<SymBranch>,
    #[cfg(feature = "smt")]
    inputs: BTreeMap<InputVar, (u32, BV)>,
}

impl PathTrace {
    pub(crate) fn len(&self) -> usize {
        self.branches.len()
    }

    pub(crate) fn branch(&self, index: usize) -> Option<&BranchConstraint> {
        self.branches.get(index).map(|b| &b.meta)
    }

    /// Solve the path prefix up to `index` with the outcome of branch
    /// `index` negated, and materialize a concrete input from the model.
    #[cfg(feature = "smt")]
    pub(crate) fn solve_flip(
        &self,
        index: usize,
        template: &RuntimeInput,
        cfg: &RuntimeConfig,
    ) -> Option<RuntimeInput> {
        if index >= self.branches.len() {
            return None;
        }
        self.solve_flip_inner(index, template, cfg)
    }

    #[cfg(not(feature = "smt"))]
    pub(crate) fn solve_flip(
        &self,
        _index: usize,
        _template: &RuntimeInput,
        _cfg: &RuntimeConfig,
    ) -> Option<RuntimeInput> {
        None
    }

    #[cfg(feature = "smt")]
    fn solve_flip_inner(
        &self,
        index: usize,
        template: &RuntimeInput,
        cfg: &RuntimeConfig,
    ) -> Option<RuntimeInput> {
        let solver = Solver::new();
        for branch in self.branches.iter().take(index) {
            let cond = branch.cond_true.as_ref()?;
            if branch.meta.taken {
                solver.assert(cond);
            } else {
                solver.assert(cond.not());
            }
        }
        let target = self.branches.get(index)?;
        let cond = target.cond_true.as_ref()?;
        if target.meta.taken {
            solver.assert(cond.not());
        } else {
            solver.assert(cond);
        }
        match solver.check() {
            SatResult::Sat => {
                let model = solver.get_model()?;
                let mut input = template.clone();
                for (var, (width, bv)) in &self.inputs {
                    let value = model.eval(bv, true).and_then(|v| v.as_u64()).unwrap_or(0);
                    apply_input_var(&mut input, *var, value, *width, cfg);
                }
                Some(input)
            }
            _ => None,
        }
    }
}

/// Apply one solver-model value to the template input. Every write goes
/// through the bounded `RuntimeInput` setters (#215): a model can never grow
/// the ctx/packet/map buffers past their caps.
fn apply_input_var(
    input: &mut RuntimeInput,
    var: InputVar,
    value: u64,
    width: u32,
    cfg: &RuntimeConfig,
) {
    match var {
        InputVar::CtxByte { off } if off >= 0 => {
            let _ = input.write_ctx_le(off as usize, 1, u64::from(value as u8));
        }
        InputVar::PacketByte { off } if off >= 0 => {
            let _ = input.write_packet_le(off as usize, 1, u64::from(value as u8));
        }
        InputVar::MapByte { fd, index, off } if off >= 0 => {
            let vsize = cfg
                .maps
                .get(&fd)
                .map(|m| m.value_size as usize)
                .unwrap_or(MAX_INPUT_MAP_VALUE_LEN);
            let _ = input.write_map_le(fd, index, off as usize, 1, u64::from(value as u8), vsize);
        }
        InputVar::HelperScalar { pc, ordinal } => {
            let _ = input.try_set_helper_scalar(pc, ordinal, value);
        }
        InputVar::Decision { pc, ordinal } => {
            let _ = input.try_set_decision(pc, ordinal, value);
        }
        _ => {
            let _ = width;
        }
    }
}

/// Symbolic state tracked alongside the sanitizing executor.
pub(crate) struct SymState {
    regs: [Option<SymVal>; NUM_REGS],
    stack: BTreeMap<(u8, usize), SymVal>,
    map_mem: BTreeMap<(u32, u64, i64), SymVal>,
    packet_mem: BTreeMap<i64, SymVal>,
    #[cfg(feature = "smt")]
    inputs: BTreeMap<InputVar, (u32, BV)>,
    branches: Vec<SymBranch>,
}

impl SymState {
    pub(crate) fn new() -> Self {
        Self {
            regs: std::array::from_fn(|_| None),
            stack: BTreeMap::new(),
            map_mem: BTreeMap::new(),
            packet_mem: BTreeMap::new(),
            #[cfg(feature = "smt")]
            inputs: BTreeMap::new(),
            branches: Vec::new(),
        }
    }

    pub(crate) fn finish(self) -> PathTrace {
        PathTrace {
            branches: self.branches,
            #[cfg(feature = "smt")]
            inputs: self.inputs,
        }
    }

    pub(crate) fn reg(&self, reg: u8) -> Option<SymVal> {
        self.regs.get(reg as usize).and_then(|v| v.clone())
    }

    pub(crate) fn set_reg(&mut self, reg: u8, value: Option<SymVal>) {
        if let Some(slot) = self.regs.get_mut(reg as usize) {
            *slot = value;
        }
    }

    /// Fresh symbolic input variable as a 64-bit value.
    fn input_var(&mut self, var: InputVar) -> SymVal {
        #[cfg(feature = "smt")]
        {
            let width = match var {
                InputVar::CtxByte { .. }
                | InputVar::PacketByte { .. }
                | InputVar::MapByte { .. } => 8u32,
                InputVar::HelperScalar { .. } | InputVar::Decision { .. } => 64u32,
            };
            let (_, bv) = self.inputs.entry(var).or_insert_with(|| {
                let name = match var {
                    InputVar::CtxByte { off } => format!("ctx_{off}"),
                    InputVar::PacketByte { off } => format!("pkt_{off}"),
                    InputVar::MapByte { fd, index, off } => {
                        format!("map_{fd}_{index}_{off}")
                    }
                    InputVar::HelperScalar { pc, ordinal } => {
                        format!("hs_{pc}_{ordinal}")
                    }
                    InputVar::Decision { pc, ordinal } => format!("dec_{pc}_{ordinal}"),
                };
                let name = format!("__rv_in_{name}");
                (width, BV::new_const(name, width))
            });
            let bv64 = if bv.get_size() == 64 {
                bv.clone()
            } else {
                bv.zero_ext(64 - bv.get_size())
            };
            SymVal {
                deps: BTreeSet::from([var]),
                bv: Some(bv64),
            }
        }
        #[cfg(not(feature = "smt"))]
        {
            let _ = self;
            SymVal::deps_only(BTreeSet::from([var]))
        }
    }

    pub(crate) fn helper_scalar(&mut self, pc: u32, ordinal: u32) -> SymVal {
        self.input_var(InputVar::HelperScalar { pc, ordinal })
    }

    /// `bpf_get_smp_processor_id` (helper 8): the return is bounded to
    /// `[0, nr_cpu_ids - 1]` (#203). The symbolic value is the raw
    /// channel value modulo `nr_cpu_ids` — the same reduction the
    /// executor applies to the concrete value — and a 1-CPU environment
    /// is the constant 0 (no input dependency).
    pub(crate) fn bounded_helper_scalar(
        &mut self,
        pc: u32,
        ordinal: u32,
        nr_cpu_ids: u32,
    ) -> SymVal {
        let n = u64::from(nr_cpu_ids.max(1));
        if n == 1 {
            return SymVal::constant(0);
        }
        let sym = self.helper_scalar(pc, ordinal);
        #[cfg(feature = "smt")]
        {
            let Some(bv) = sym.bv.as_ref() else {
                return sym;
            };
            let bounded = bv.bvurem(BV::from_u64(n, 64));
            SymVal {
                deps: sym.deps,
                bv: Some(bounded),
            }
        }
        #[cfg(not(feature = "smt"))]
        {
            sym
        }
    }

    pub(crate) fn decision(&mut self, pc: u32, ordinal: u32) -> SymVal {
        self.input_var(InputVar::Decision { pc, ordinal })
    }

    pub(crate) fn ctx_load(&mut self, off: i32, size: usize) -> SymVal {
        // Bound symbolic ctx offsets to the modelled context cap (#215).
        if off < 0 || off as usize >= MAX_INPUT_CTX_LEN || size > MAX_INPUT_CTX_LEN - off as usize {
            return SymVal::unknown();
        }
        let vars: Vec<InputVar> = (0..size)
            .map(|i| InputVar::CtxByte {
                off: off + i as i32,
            })
            .collect();
        self.load_input_bytes(&vars)
    }

    pub(crate) fn packet_load(&mut self, off: i64, size: usize) -> SymVal {
        // Bound symbolic packet offsets to the modelled packet cap (#215).
        // Legacy LD_ABS/LD_IND immediates are i32 values (up to 2^31-1); an
        // out-of-range load returns 0 in the concrete model and must not
        // create PacketByte variables that would resize the packet to GBs.
        if off < 0 || size > MAX_INPUT_PACKET_LEN || off as usize > MAX_INPUT_PACKET_LEN - size {
            return SymVal::constant(0);
        }
        let mut deps = BTreeSet::new();
        #[cfg(feature = "smt")]
        let mut bv: Option<BV> = Some(BV::from_u64(0, 64));
        for i in 0..size {
            let byte_off = off + i as i64;
            let byte = if let Some(stored) = self.packet_mem.get(&byte_off) {
                stored.clone()
            } else {
                self.input_var(InputVar::PacketByte { off: byte_off })
            };
            deps.extend(byte.deps.iter().copied());
            #[cfg(feature = "smt")]
            {
                let Some(acc) = bv.take() else {
                    continue;
                };
                let Some(byte_bv) = byte.bv.as_ref() else {
                    bv = None;
                    continue;
                };
                let low = byte_bv.bvand(BV::from_u64(0xff, 64));
                let shifted = low.bvshl(BV::from_u64(8 * i as u64, 64));
                bv = Some(acc.bvor(&shifted));
            }
        }
        #[cfg(feature = "smt")]
        {
            SymVal { deps, bv }
        }
        #[cfg(not(feature = "smt"))]
        {
            SymVal::deps_only(deps)
        }
    }

    fn load_input_bytes(&mut self, vars: &[InputVar]) -> SymVal {
        let mut deps = BTreeSet::new();
        #[cfg(feature = "smt")]
        let mut bv: Option<BV> = Some(BV::from_u64(0, 64));
        for (i, var) in vars.iter().enumerate() {
            let v = self.input_var(*var);
            deps.extend(v.deps.iter().copied());
            #[cfg(feature = "smt")]
            {
                let Some(acc) = bv.take() else {
                    continue;
                };
                let Some(byte_bv) = v.bv.as_ref() else {
                    bv = None;
                    continue;
                };
                let low = byte_bv.bvand(BV::from_u64(0xff, 64));
                let shifted = low.bvshl(BV::from_u64(8 * i as u64, 64));
                bv = Some(acc.bvor(&shifted));
            }
        }
        #[cfg(feature = "smt")]
        {
            SymVal { deps, bv }
        }
        #[cfg(not(feature = "smt"))]
        {
            SymVal::deps_only(deps)
        }
    }

    pub(crate) fn stack_load(
        &self,
        frame: u8,
        base: usize,
        size: usize,
        sign_extend: bool,
    ) -> Option<SymVal> {
        let mut deps = BTreeSet::new();
        #[cfg(feature = "smt")]
        let mut bv: Option<BV> = Some(BV::from_u64(0, 64));
        for i in 0..size {
            let byte = self.stack.get(&(frame, base + i))?;
            deps.extend(byte.deps.iter().copied());
            #[cfg(feature = "smt")]
            {
                let acc = bv.take()?;
                let byte_bv = byte.bv.as_ref()?;
                let low = byte_bv.bvand(BV::from_u64(0xff, 64));
                let shifted = low.bvshl(BV::from_u64(8 * i as u64, 64));
                bv = Some(acc.bvor(&shifted));
            }
        }
        #[cfg(feature = "smt")]
        let bv = if let Some(v) = bv {
            if sign_extend && size < 8 {
                let width = (size * 8) as u32;
                Some(v.extract(width - 1, 0).sign_ext(64 - width))
            } else {
                Some(v)
            }
        } else {
            None
        };
        Some(SymVal {
            deps,
            #[cfg(feature = "smt")]
            bv,
        })
    }

    pub(crate) fn stack_store(
        &mut self,
        frame: u8,
        base: usize,
        size: usize,
        value: Option<&SymVal>,
    ) {
        let bytes = split_bytes(value, size);
        for (i, byte) in bytes.into_iter().enumerate() {
            self.stack.insert((frame, base + i), byte);
        }
    }

    pub(crate) fn map_load(
        &mut self,
        fd: u32,
        index: u64,
        off: i64,
        size: usize,
        sign_extend: bool,
    ) -> SymVal {
        if off < 0 {
            return SymVal::unknown();
        }
        let mut bytes = Vec::with_capacity(size);
        for i in 0..size {
            let byte_off = off + i as i64;
            if let Some(stored) = self.map_mem.get(&(fd, index, byte_off)) {
                bytes.push(stored.clone());
            } else {
                let var = InputVar::MapByte {
                    fd,
                    index,
                    off: byte_off,
                };
                bytes.push(self.input_var(var));
            }
        }
        let deps: BTreeSet<InputVar> = bytes.iter().flat_map(|b| b.deps.iter().copied()).collect();
        #[cfg(feature = "smt")]
        let bv = {
            let mut acc: Option<BV> = Some(BV::from_u64(0, 64));
            for (i, byte) in bytes.iter().enumerate() {
                let Some(cur) = acc.take() else {
                    break;
                };
                let Some(byte_bv) = byte.bv.as_ref() else {
                    acc = None;
                    break;
                };
                let low = byte_bv.bvand(BV::from_u64(0xff, 64));
                let shifted = low.bvshl(BV::from_u64(8 * i as u64, 64));
                acc = Some(cur.bvor(&shifted));
            }
            let bv = acc;
            if let Some(v) = bv {
                if sign_extend && size < 8 {
                    let width = (size * 8) as u32;
                    Some(v.extract(width - 1, 0).sign_ext(64 - width))
                } else {
                    Some(v)
                }
            } else {
                None
            }
        };
        SymVal {
            deps,
            #[cfg(feature = "smt")]
            bv,
        }
    }

    pub(crate) fn map_store(
        &mut self,
        fd: u32,
        index: u64,
        off: i64,
        size: usize,
        value: Option<&SymVal>,
    ) {
        if off < 0 {
            return;
        }
        let bytes = split_bytes(value, size);
        for (i, byte) in bytes.into_iter().enumerate() {
            self.map_mem.insert((fd, index, off + i as i64), byte);
        }
    }

    pub(crate) fn packet_store(&mut self, off: i64, size: usize, value: Option<&SymVal>) {
        if off < 0 {
            return;
        }
        let bytes = split_bytes(value, size);
        for (i, byte) in bytes.into_iter().enumerate() {
            self.packet_mem.insert(off + i as i64, byte);
        }
    }

    pub(crate) fn stack_bytes(&self, frame: u8, base: usize, size: usize) -> Option<SymVal> {
        self.stack_load(frame, base, size, false)
    }

    pub(crate) fn mov32(&self, a: &SymVal) -> SymVal {
        #[cfg(feature = "smt")]
        let bv = a.bv.as_ref().map(|v| v.extract(31, 0).zero_ext(32));
        SymVal {
            deps: a.deps.clone(),
            #[cfg(feature = "smt")]
            bv,
        }
    }

    pub(crate) fn alu(&self, op: AluOp, width: AluWidth, a: &SymVal, b: &SymVal) -> SymVal {
        let mut deps = a.deps.clone();
        deps.extend(b.deps.iter().copied());
        #[cfg(feature = "smt")]
        let bv = match (a.bv.as_ref(), b.bv.as_ref()) {
            (Some(ab), Some(bb)) => alu_bv(op, width, ab, bb),
            _ => None,
        };
        SymVal {
            deps,
            #[cfg(feature = "smt")]
            bv,
        }
    }

    pub(crate) fn mul_high_deps(&self, a: &SymVal, b: &SymVal) -> SymVal {
        let mut deps = a.deps.clone();
        deps.extend(b.deps.iter().copied());
        SymVal {
            deps,
            #[cfg(feature = "smt")]
            bv: None,
        }
    }

    pub(crate) fn record_branch(
        &mut self,
        meta: BranchConstraint,
        a: Option<&SymVal>,
        b: Option<&SymVal>,
    ) {
        #[cfg(feature = "smt")]
        let cond_true = match (a.and_then(|v| v.bv.as_ref()), b.and_then(|v| v.bv.as_ref())) {
            (Some(ab), Some(bb)) => eval_cond(meta.op, meta.width, ab, bb),
            _ => None,
        };
        self.branches.push(SymBranch {
            meta,
            #[cfg(feature = "smt")]
            cond_true,
        });
    }

    /// Symbolic result of a map lookup: zero on the miss/out-of-range path,
    /// a nonzero synthetic pointer value on success.
    ///
    /// `elide_nullness` mirrors `can_elide_value_nullness()`
    /// (kernel/bpf/verifier.c:13659): an ARRAY map lookup returns NULL exactly
    /// when the index is out of range (`array_map_lookup_elem()`), and the
    /// verifier clears `PTR_MAYBE_NULL` once the key is proven below
    /// `max_entries`. The miss decision then does not affect the result and is
    /// not part of the dependencies.
    pub(crate) fn map_lookup_result(
        &mut self,
        decision: &SymVal,
        index_bits: u64,
        index_sym: Option<&SymVal>,
        max_entries: u64,
        nonzero_ptr_bits: u64,
        elide_nullness: bool,
    ) -> SymVal {
        let mut deps = if elide_nullness {
            BTreeSet::new()
        } else {
            decision.deps.clone()
        };
        if let Some(idx) = index_sym {
            deps.extend(idx.deps.iter().copied());
        }
        #[cfg(feature = "smt")]
        let bv = if elide_nullness {
            let out = match index_sym.and_then(|v| v.bv.as_ref()) {
                Some(idx) => idx.bvuge(BV::from_u64(max_entries, 64)),
                None => Bool::from_bool(index_bits >= max_entries),
            };
            Some(out.ite(&BV::from_u64(0, 64), &BV::from_u64(nonzero_ptr_bits, 64)))
        } else {
            decision.bv.as_ref().map(|d| {
                let miss = d.bvand(BV::from_u64(1, 64)).eq(BV::from_u64(0, 64)).not();
                let out = match index_sym.and_then(|v| v.bv.as_ref()) {
                    Some(idx) => idx.bvuge(BV::from_u64(max_entries, 64)),
                    None => Bool::from_bool(index_bits >= max_entries),
                };
                let fail = Bool::or(&[&miss, &out]);
                fail.ite(&BV::from_u64(0, 64), &BV::from_u64(nonzero_ptr_bits, 64))
            })
        };
        SymVal {
            deps,
            #[cfg(feature = "smt")]
            bv,
        }
    }

    /// Symbolic result of `map_update`/`map_delete` success check.
    pub(crate) fn map_update_result(
        &mut self,
        decision: &SymVal,
        index_bits: u64,
        index_sym: Option<&SymVal>,
        max_entries: u64,
        fail_value: u64,
    ) -> SymVal {
        let mut deps = decision.deps.clone();
        if let Some(idx) = index_sym {
            deps.extend(idx.deps.iter().copied());
        }
        #[cfg(feature = "smt")]
        let bv = decision.bv.as_ref().map(|d| {
            let miss = d.bvand(BV::from_u64(1, 64)).eq(BV::from_u64(0, 64)).not();
            let out = match index_sym.and_then(|v| v.bv.as_ref()) {
                Some(idx) => idx.bvuge(BV::from_u64(max_entries, 64)),
                None => Bool::from_bool(index_bits >= max_entries),
            };
            let fail = Bool::or(&[&miss, &out]);
            fail.ite(&BV::from_u64(fail_value, 64), &BV::from_u64(0, 64))
        });
        SymVal {
            deps,
            #[cfg(feature = "smt")]
            bv,
        }
    }

    pub(crate) fn ringbuf_reserve_result(
        &mut self,
        decision: &SymVal,
        size_bits: u64,
        size_sym: Option<&SymVal>,
        nonzero_ptr_bits: u64,
    ) -> SymVal {
        let mut deps = decision.deps.clone();
        if let Some(sz) = size_sym {
            deps.extend(sz.deps.iter().copied());
        }
        #[cfg(feature = "smt")]
        let bv = decision.bv.as_ref().map(|d| {
            let miss = d.bvand(BV::from_u64(1, 64)).eq(BV::from_u64(0, 64)).not();
            let bad = match size_sym.and_then(|v| v.bv.as_ref()) {
                Some(sz) => Bool::or(&[
                    &sz.eq(BV::from_u64(0, 64)),
                    &sz.bvugt(BV::from_u64(1u64 << 20, 64)),
                ]),
                None => Bool::from_bool(size_bits == 0 || size_bits > (1 << 20)),
            };
            let fail = Bool::or(&[&miss, &bad]);
            fail.ite(&BV::from_u64(0, 64), &BV::from_u64(nonzero_ptr_bits, 64))
        });
        SymVal {
            deps,
            #[cfg(feature = "smt")]
            bv,
        }
    }

    /// Constant helper scalar result.
    pub(crate) fn constant_value(value: u64) -> SymVal {
        SymVal::constant(value)
    }
}

fn split_bytes(value: Option<&SymVal>, size: usize) -> Vec<SymVal> {
    #[cfg(feature = "smt")]
    if let Some(v) = value {
        let deps = v.deps.clone();
        if let Some(bv) = v.bv.as_ref() {
            return (0..size)
                .map(|i| SymVal {
                    deps: deps.clone(),
                    bv: Some(bv.extract(8 * i as u32 + 7, 8 * i as u32).zero_ext(56)),
                })
                .collect();
        }
        return (0..size)
            .map(|_| SymVal {
                deps: deps.clone(),
                bv: None,
            })
            .collect();
    }
    (0..size)
        .map(|_| {
            #[cfg(feature = "smt")]
            {
                SymVal {
                    deps: BTreeSet::new(),
                    bv: None,
                }
            }
            #[cfg(not(feature = "smt"))]
            {
                SymVal::unknown()
            }
        })
        .collect()
}

#[cfg(feature = "smt")]
fn alu_bv(op: AluOp, width: AluWidth, a: &BV, b: &BV) -> Option<BV> {
    match width {
        AluWidth::W64 => alu_bv_w(op, 64, a, b),
        AluWidth::W32 => {
            let a32 = a.extract(31, 0);
            let b32 = b.extract(31, 0);
            alu_bv_w(op, 32, &a32, &b32).map(|r| r.zero_ext(32))
        }
    }
}

#[cfg(feature = "smt")]
fn alu_bv_w(op: AluOp, width: u32, a: &BV, b: &BV) -> Option<BV> {
    let zero = BV::from_u64(0, width);
    let mask = BV::from_u64((width - 1) as u64, width);
    Some(match op {
        AluOp::Add => a.bvadd(b),
        AluOp::Sub => a.bvsub(b),
        AluOp::And => a.bvand(b),
        AluOp::Or => a.bvor(b),
        AluOp::Xor => a.bvxor(b),
        AluOp::Mul => a.bvmul(b),
        AluOp::Div => {
            let q = a.bvudiv(b);
            b.eq(&zero).ite(&zero, &q)
        }
        AluOp::Mod => {
            let r = a.bvurem(b);
            b.eq(&zero).ite(a, &r)
        }
        AluOp::Neg => a.bvneg(),
        AluOp::Lsh => {
            let sh = b.bvand(&mask);
            a.bvshl(&sh)
        }
        AluOp::Rsh => {
            let sh = b.bvand(&mask);
            a.bvlshr(&sh)
        }
        AluOp::Arsh => {
            let sh = b.bvand(&mask);
            a.bvashr(&sh)
        }
    })
}

#[cfg(feature = "smt")]
fn eval_cond(op: BranchOp, width: u32, a: &BV, b: &BV) -> Option<Bool> {
    let a = if width == 64 {
        a.clone()
    } else {
        a.extract(width - 1, 0)
    };
    let b = if width == 64 {
        b.clone()
    } else {
        b.extract(width - 1, 0)
    };
    Some(match op {
        BranchOp::Eq => a.eq(&b),
        BranchOp::Ne => a.eq(&b).not(),
        BranchOp::Gt => a.bvugt(&b),
        BranchOp::Ge => a.bvuge(&b),
        BranchOp::Lt => a.bvult(&b),
        BranchOp::Le => a.bvule(&b),
        BranchOp::Sgt => a.bvsgt(&b),
        BranchOp::Sge => a.bvsge(&b),
        BranchOp::Slt => a.bvslt(&b),
        BranchOp::Sle => a.bvsle(&b),
        BranchOp::Set => a.bvand(&b).eq(BV::from_u64(0, width)).not(),
    })
}

/// Map a concrete provenance origin to the input bytes it may depend on as
/// a fallback when no symbolic expression is available.
pub(crate) fn origin_inputs(origin: Origin, width: u32) -> BTreeSet<InputVar> {
    let mut out = BTreeSet::new();
    let bytes = width.max(1).div_ceil(8).max(1) as i64;
    match origin {
        Origin::Ctx { off, size } if off >= 0 => {
            let start = off as usize;
            if start < MAX_INPUT_CTX_LEN {
                let count = (size as usize).max(1).min(MAX_INPUT_CTX_LEN - start);
                for i in 0..count {
                    out.insert(InputVar::CtxByte {
                        off: off + i as i32,
                    });
                }
            }
        }
        Origin::Map { fd, index, off } if off >= 0 => {
            let start = off as usize;
            if start < MAX_INPUT_MAP_VALUE_LEN {
                let count = (bytes as usize).min(MAX_INPUT_MAP_VALUE_LEN - start);
                for i in 0..count {
                    out.insert(InputVar::MapByte {
                        fd,
                        index,
                        off: off + i as i64,
                    });
                }
            }
        }
        _ => {}
    }
    out
}

/// Unused import guard for TraceSummary when building without z3.
#[allow(dead_code)]
fn _trace_type_anchor(_: &TraceSummary) {}
