// ── Sanitizing runtime executor ─────────────────────────────────────────────
//!
//! One deterministic execution of decoded eBPF bytecode with byte-granular
//! definedness and explicit pointer provenance. Every memory access is
//! validated before it happens; the first violation is returned with its
//! pc, region, offset, width and value provenance.

use std::collections::{BTreeMap, HashMap};

use crate::env::MapInfo;
use crate::exec::{AluOp, AluWidth, alu_const32, alu_const64, branch_target};
use crate::helper::{ArgType, helper_prototype};
use crate::insn::{BpfInsn, Jmp32Op, MulHigh, disassemble};
use crate::state::{MAX_CALL_FRAMES, NUM_REGS};

/// Upper bound of a JIT stack frame (`MAX_BPF_STACK_JIT = 2048` on
/// bpf-next x86_64); the active bound is `RuntimeConfig::stack_limit`.
const MAX_STACK_SIZE: usize = 2048;

use super::{
    GapClass, Origin, Ptr, PtrRegion, RtValue, RuntimeConfig, RuntimeInput, RuntimeOutcome,
    RuntimeStatus, TraceSummary, Violation,
};

type R<T> = Result<T, ExecError>;

enum ExecError {
    Violation(Violation),
    Unsupported { pc: u32, reason: String },
}

enum Step {
    Next(u32),
    Exit(Option<u64>),
}

#[derive(Clone)]
struct StackFrame {
    bytes: [u8; MAX_STACK_SIZE],
    defined: [bool; MAX_STACK_SIZE],
    /// A full 8-byte aligned slot written with a pointer keeps its
    /// provenance (spill/fill roundtrip).
    slot_ptrs: [Option<Ptr>; MAX_STACK_SIZE / 8],
}

impl StackFrame {
    fn new() -> Self {
        Self {
            bytes: [0u8; MAX_STACK_SIZE],
            defined: [false; MAX_STACK_SIZE],
            slot_ptrs: [None; MAX_STACK_SIZE / 8],
        }
    }
}

#[derive(Clone, Copy)]
struct SavedRegs {
    regs: [Option<RtValue>; NUM_REGS],
    ret_pc: u32,
    unwound: bool,
}

struct MapCell {
    bytes: Vec<u8>,
    defined: Vec<bool>,
}

struct RingSlice {
    bytes: Vec<u8>,
    defined: Vec<bool>,
    released: bool,
}

#[derive(Clone, Copy)]
struct DynptrSlot {
    /// Pointer to the start of the dynptr range (a map value pointer with
    /// its offset).
    target: Ptr,
    len: u32,
}

struct Memory {
    cells: BTreeMap<(u32, u64), MapCell>,
    ring: Vec<RingSlice>,
    dynptrs: HashMap<(u8, i64), DynptrSlot>,
}

impl Memory {
    fn new() -> Self {
        Self {
            cells: BTreeMap::new(),
            ring: Vec::new(),
            dynptrs: HashMap::new(),
        }
    }
}

struct Exec<'a> {
    prog: &'a [BpfInsn],
    cfg: &'a RuntimeConfig,
    input: &'a RuntimeInput,
    regs: [Option<RtValue>; NUM_REGS],
    frames: Vec<StackFrame>,
    saved: Vec<SavedRegs>,
    ret_pc: u32,
    unwound: bool,
    packet: Vec<u8>,
    mem: Memory,
    scalar_cursor: usize,
    decision_cursor: usize,
    visits: HashMap<u32, usize>,
    trace: TraceSummary,
}

/// Run one deterministic execution.
pub(super) fn run(prog: &[BpfInsn], cfg: &RuntimeConfig, input: &RuntimeInput) -> RuntimeOutcome {
    let mut regs = [None; NUM_REGS];
    regs[1] = Some(RtValue::Ptr(Ptr::new(PtrRegion::Ctx, 0)));
    regs[10] = Some(RtValue::Ptr(Ptr::new(PtrRegion::Stack { frame: 0 }, 0)));
    let mut ex = Exec {
        prog,
        cfg,
        input,
        regs,
        frames: vec![StackFrame::new()],
        saved: Vec::new(),
        ret_pc: 0,
        unwound: false,
        packet: input.packet.clone(),
        mem: Memory::new(),
        scalar_cursor: 0,
        decision_cursor: 0,
        visits: HashMap::new(),
        trace: TraceSummary::default(),
    };
    let status = ex.execute();
    if matches!(status, RuntimeStatus::Clean) {
        for (key, cell) in &ex.mem.cells {
            ex.trace.map_writes.insert(*key, cell.bytes.clone());
        }
    }
    RuntimeOutcome {
        status,
        trace: ex.trace,
    }
}

impl Exec<'_> {
    fn curframe(&self) -> u8 {
        (self.frames.len() - 1) as u8
    }

    fn execute(&mut self) -> RuntimeStatus {
        let mut pc: u32 = 0;
        let mut prev: Option<u32> = None;
        loop {
            self.trace.steps += 1;
            if self.trace.steps > self.cfg.max_steps {
                return RuntimeStatus::BudgetExceeded;
            }
            let visits = self.visits.entry(pc).or_insert(0);
            *visits += 1;
            if *visits > self.cfg.max_pc_visits {
                return RuntimeStatus::BudgetExceeded;
            }
            let Some(insn) = self.prog.get(pc as usize) else {
                return RuntimeStatus::Unsupported {
                    pc,
                    reason: "pc out of range".to_string(),
                };
            };
            self.trace.pcs.insert(pc);
            if let Some(prev_pc) = prev {
                self.trace.edges.insert((prev_pc, pc));
            }
            match self.step(pc, insn) {
                Ok(Step::Next(next)) => {
                    prev = Some(pc);
                    pc = next;
                }
                Ok(Step::Exit(retval)) => {
                    self.trace.exit_pc = Some(pc);
                    self.trace.retval = retval;
                    return RuntimeStatus::Clean;
                }
                Err(ExecError::Violation(v)) => return RuntimeStatus::Violation(v),
                Err(ExecError::Unsupported { pc, reason }) => {
                    return RuntimeStatus::Unsupported { pc, reason };
                }
            }
        }
    }

    // ── diagnostics ────────────────────────────────────────────────────────

    #[allow(clippy::too_many_arguments)]
    fn viol(
        &self,
        pc: u32,
        insn: &BpfInsn,
        class: GapClass,
        region: impl Into<String>,
        offset: i64,
        width: u32,
        detail: impl Into<String>,
        origin: Origin,
    ) -> ExecError {
        let mut v = Violation::new(pc, disassemble(insn), class, region, offset, width, detail);
        v = v.with_origin(origin);
        ExecError::Violation(v)
    }

    fn unsupported(&self, pc: u32, reason: impl Into<String>) -> ExecError {
        ExecError::Unsupported {
            pc,
            reason: reason.into(),
        }
    }

    fn check_reg(&self, pc: u32, reg: u8) -> R<()> {
        if (reg as usize) >= NUM_REGS {
            return Err(self.unsupported(pc, format!("invalid register r{reg}")));
        }
        Ok(())
    }

    fn read_reg(&self, pc: u32, insn: &BpfInsn, reg: u8) -> R<RtValue> {
        self.check_reg(pc, reg)?;
        match self.regs[reg as usize] {
            None => Err(self.viol(
                pc,
                insn,
                GapClass::G5,
                "register",
                reg as i64,
                8,
                format!("read of uninitialized register r{reg}"),
                Origin::Unknown,
            )),
            Some(RtValue::Scalar { defined: false, .. }) => Err(self.viol(
                pc,
                insn,
                GapClass::G5,
                "register",
                reg as i64,
                8,
                format!("read of undefined scalar in r{reg}"),
                Origin::Unknown,
            )),
            Some(v) => Ok(v),
        }
    }

    fn read_scalar(&self, pc: u32, insn: &BpfInsn, reg: u8) -> R<(u64, Origin)> {
        match self.read_reg(pc, insn, reg)? {
            RtValue::Scalar { bits, origin, .. } => Ok((bits, origin)),
            RtValue::Ptr(p) => Err(self.viol(
                pc,
                insn,
                GapClass::G3,
                p.region_name(),
                p.offset,
                8,
                format!("scalar operation on pointer r{reg}"),
                p.origin,
            )),
        }
    }

    /// Read an operand as a 64-bit number for operations the kernel classifies
    /// as `to_scalar` under `allow_ptr_leaks` (multiply/high-mul, conditional
    /// compares). Privileged programs may see a pointer's bits as a number;
    /// unprivileged programs get the normal pointer/scalar violation.
    fn read_bits_allow_ptr_leaks(&self, pc: u32, insn: &BpfInsn, reg: u8) -> R<(u64, Origin)> {
        match self.read_reg(pc, insn, reg)? {
            RtValue::Scalar { bits, origin, .. } => Ok((bits, origin)),
            RtValue::Ptr(p) if self.cfg.privileged => Ok((p.bits(), p.origin)),
            RtValue::Ptr(p) => Err(self.viol(
                pc,
                insn,
                GapClass::G3,
                p.region_name(),
                p.offset,
                8,
                format!("scalar operation on pointer r{reg}"),
                p.origin,
            )),
        }
    }

    fn write_reg(&mut self, reg: u8, value: RtValue) {
        self.regs[reg as usize] = Some(value);
    }

    // ── memory helpers ─────────────────────────────────────────────────────

    fn ensure_cell(&mut self, fd: u32, index: u64) -> &mut MapCell {
        if !self.mem.cells.contains_key(&(fd, index)) {
            let vsize = self
                .cfg
                .maps
                .get(&fd)
                .map(|m| m.value_size as usize)
                .unwrap_or(0);
            let mut bytes = vec![0u8; vsize];
            if let Some(src) = self.input.map_values.get(&(fd, index)) {
                let n = src.len().min(vsize);
                bytes[..n].copy_from_slice(&src[..n]);
            }
            let defined = vec![true; vsize];
            self.mem
                .cells
                .insert((fd, index), MapCell { bytes, defined });
        }
        self.mem.cells.get_mut(&(fd, index)).expect("just inserted")
    }

    #[allow(clippy::too_many_arguments)]
    fn stack_range(
        &self,
        pc: u32,
        insn: &BpfInsn,
        frame: u8,
        off: i64,
        size: usize,
        is_write: bool,
        origin: Origin,
    ) -> R<usize> {
        let limit = self.cfg.stack_limit as i64;
        if off >= 0 || off < -limit || off + size as i64 > 0 {
            let class = if is_write { GapClass::G1 } else { GapClass::G2 };
            return Err(self.viol(
                pc,
                insn,
                class,
                format!("stack[frame={frame}]"),
                off,
                size as u32,
                format!("stack access at r10{off:+} (width {size}) is outside the frame"),
                origin,
            ));
        }
        if off.rem_euclid(size as i64) != 0 {
            let class = if is_write { GapClass::G1 } else { GapClass::G2 };
            return Err(self.viol(
                pc,
                insn,
                class,
                format!("stack[frame={frame}]"),
                off,
                size as u32,
                format!("misaligned stack access at r10{off:+} (width {size})"),
                origin,
            ));
        }
        if (frame as usize) >= self.frames.len() {
            return Err(self.unsupported(pc, format!("stack pointer to inactive frame {frame}")));
        }
        Ok((off + self.cfg.stack_limit as i64) as usize)
    }

    #[allow(clippy::too_many_arguments)]
    fn stack_store(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        frame: u8,
        off: i64,
        size: usize,
        value: RtValue,
        origin: Origin,
    ) -> R<()> {
        let b = self.stack_range(pc, insn, frame, off, size, true, origin)?;
        let first = b / 8;
        let last = (b + size - 1) / 8;
        // unprivileged: a partial write over a slot holding a spilled pointer
        // is rejected (`check_stack_write_fixed_off`); privileged permits it
        // and the slot loses pointer provenance.
        if !self.cfg.privileged
            && size != 8
            && (first..=last).any(|slot| self.frames[frame as usize].slot_ptrs[slot].is_some())
        {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G3,
                format!("stack[frame={frame}]"),
                off,
                size as u32,
                "partial store corrupts a spilled pointer slot",
                origin,
            ));
        }
        match value {
            RtValue::Ptr(p) if size == 8 && b % 8 == 0 => {
                let bits = p.bits().to_le_bytes();
                let frame_mem = &mut self.frames[frame as usize];
                frame_mem.bytes[b..b + 8].copy_from_slice(&bits);
                for d in &mut frame_mem.defined[b..b + 8] {
                    *d = true;
                }
                frame_mem.slot_ptrs[b / 8] = Some(p);
            }
            RtValue::Ptr(p) => {
                if !self.cfg.privileged {
                    return Err(self.viol(
                        pc,
                        insn,
                        GapClass::G3,
                        p.region_name(),
                        p.offset,
                        size as u32,
                        "partial or unaligned store of a pointer value",
                        p.origin,
                    ));
                }
                // privileged (allow_ptr_leaks): the written bytes become a
                // plain scalar (`STACK_MISC`), losing pointer provenance.
                let src = p.bits().to_le_bytes();
                let frame_mem = &mut self.frames[frame as usize];
                frame_mem.bytes[b..b + size].copy_from_slice(&src[..size]);
                for d in &mut frame_mem.defined[b..b + size] {
                    *d = true;
                }
                for slot in first..=last {
                    frame_mem.slot_ptrs[slot] = None;
                }
            }
            RtValue::Scalar { bits, .. } => {
                let src = bits.to_le_bytes();
                let frame_mem = &mut self.frames[frame as usize];
                frame_mem.bytes[b..b + size].copy_from_slice(&src[..size]);
                for d in &mut frame_mem.defined[b..b + size] {
                    *d = true;
                }
                for slot in first..=last {
                    frame_mem.slot_ptrs[slot] = None;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn stack_load(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        frame: u8,
        off: i64,
        size: usize,
        sign_extend: bool,
        origin: Origin,
    ) -> R<RtValue> {
        let b = self.stack_range(pc, insn, frame, off, size, false, origin)?;
        let frame_mem = &self.frames[frame as usize];
        if let Some(i) = (b..b + size).find(|&i| !frame_mem.defined[i]) {
            // privileged loaders allow uninitialized stack reads
            // (allow_uninit_stack): model the residue as an unknown
            // zero scalar instead of a G5 violation
            if !self.cfg.privileged {
                return Err(self.viol(
                    pc,
                    insn,
                    GapClass::G5,
                    format!("stack[frame={frame}]"),
                    i as i64 - self.cfg.stack_limit as i64,
                    1,
                    format!(
                        "read of uninitialized stack byte at r10{:+}",
                        i as i64 - self.cfg.stack_limit as i64
                    ),
                    Origin::Stack,
                ));
            }
        }
        // full aligned 8-byte load of a spilled pointer restores provenance
        if size == 8
            && b % 8 == 0
            && let Some(p) = frame_mem.slot_ptrs[b / 8]
        {
            return Ok(RtValue::Ptr(p));
        }
        // narrow load overlapping a spilled pointer leaks pointer bits. The
        // kernel takes the variable-offset stack read path under allow_ptr_leaks
        // (`check_stack_read_fixed_off` caller: "a part of a pointer is a
        // number") and yields an unknown scalar; unprivileged rejects it.
        let first = b / 8;
        let last = (b + size - 1) / 8;
        if !self.cfg.privileged
            && (first..=last).any(|slot| frame_mem.slot_ptrs[slot].is_some())
        {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G3,
                format!("stack[frame={frame}]"),
                off,
                size as u32,
                "narrow load of a spilled pointer exposes pointer bits as a scalar",
                Origin::Stack,
            ));
        }
        let mut raw: u64 = 0;
        for i in 0..size {
            let byte = if frame_mem.defined[b + i] {
                frame_mem.bytes[b + i]
            } else {
                0
            };
            raw |= (byte as u64) << (8 * i);
        }
        let bits = if sign_extend && size < 8 {
            let shift = 64 - 8 * size;
            (((raw << shift) as i64) >> shift) as u64
        } else {
            raw
        };
        Ok(RtValue::Scalar {
            bits,
            defined: true,
            origin: Origin::Stack,
        })
    }

    fn read_stack_bytes(
        &self,
        pc: u32,
        insn: &BpfInsn,
        value: RtValue,
        size: usize,
        what: &str,
    ) -> R<Vec<u8>> {
        let RtValue::Ptr(Ptr {
            region: PtrRegion::Stack { frame },
            offset,
            ..
        }) = value
        else {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                "helper-arg",
                0,
                size as u32,
                format!("{what}: expected a stack pointer buffer"),
                Origin::Unknown,
            ));
        };
        let limit = self.cfg.stack_limit as i64;
        if offset >= 0 || offset < -limit || offset + size as i64 > 0 {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G2,
                format!("stack[frame={frame}]"),
                offset,
                size as u32,
                format!("{what}: helper buffer access outside the stack frame"),
                Origin::Stack,
            ));
        }
        if (frame as usize) >= self.frames.len() {
            return Err(self.unsupported(pc, format!("{what}: stack pointer to inactive frame")));
        }
        let b = (offset + self.cfg.stack_limit as i64) as usize;
        let frame_mem = &self.frames[frame as usize];
        for i in b..b + size {
            if !frame_mem.defined[i] && !self.cfg.privileged {
                return Err(self.viol(
                    pc,
                    insn,
                    GapClass::G5,
                    format!("stack[frame={frame}]"),
                    i as i64 - self.cfg.stack_limit as i64,
                    1,
                    format!("{what}: read of uninitialized stack byte"),
                    Origin::Stack,
                ));
            }
        }
        // privileged (CAP_PERFMON / allow_uninit_stack): uninitialized stack
        // bytes passed to helpers are accepted and read as residue (zero).
        let out = (b..b + size)
            .map(|i| if frame_mem.defined[i] { frame_mem.bytes[i] } else { 0 })
            .collect();
        Ok(out)
    }

    fn write_stack_bytes(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        value: RtValue,
        bytes: &[u8],
    ) -> R<()> {
        let RtValue::Ptr(Ptr {
            region: PtrRegion::Stack { frame },
            offset,
            ..
        }) = value
        else {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                "helper-arg",
                0,
                bytes.len() as u32,
                "helper write: expected a stack pointer destination",
                Origin::Unknown,
            ));
        };
        let limit = self.cfg.stack_limit as i64;
        if offset >= 0 || offset < -limit || offset + bytes.len() as i64 > 0 {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G1,
                format!("stack[frame={frame}]"),
                offset,
                bytes.len() as u32,
                "helper write outside the stack frame",
                Origin::Stack,
            ));
        }
        if (frame as usize) >= self.frames.len() {
            return Err(self.unsupported(pc, "helper write to inactive frame"));
        }
        let b = (offset + self.cfg.stack_limit as i64) as usize;
        let frame_mem = &mut self.frames[frame as usize];
        frame_mem.bytes[b..b + bytes.len()].copy_from_slice(bytes);
        for d in &mut frame_mem.defined[b..b + bytes.len()] {
            *d = true;
        }
        let first = b / 8;
        let last = (b + bytes.len() - 1) / 8;
        for slot in first..=last {
            frame_mem.slot_ptrs[slot] = None;
        }
        Ok(())
    }

    /// Resolve a map pointer region into (fd, index, map byte offset, valid
    /// range length, region label) for access `insn_off` bytes from the
    /// pointer.
    fn map_resolve(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        ptr: Ptr,
        insn_off: i64,
        size: usize,
        is_write: bool,
    ) -> R<(u32, u64, i64, usize)> {
        let map_fd = match ptr.region {
            PtrRegion::MapValue { fd, .. } | PtrRegion::MapSlice { fd, .. } => fd,
            _ => {
                return Err(self.unsupported(pc, "map access through a non-map pointer"));
            }
        };
        if !self.cfg.maps.contains_key(&map_fd) {
            return Err(self.unsupported(
                pc,
                format!("map fd {map_fd} has no map metadata in this environment"),
            ));
        }
        let (fd, index, base_off, len, label) = match ptr.region {
            PtrRegion::MapValue { fd, index } => {
                let len = self
                    .cfg
                    .maps
                    .get(&fd)
                    .map(|m| m.value_size as usize)
                    .unwrap_or(0);
                (
                    fd,
                    index,
                    0i64,
                    len,
                    format!("map-value[fd={fd},index={index}]"),
                )
            }
            PtrRegion::MapSlice {
                fd,
                index,
                base,
                len,
            } => (
                fd,
                index,
                base,
                len as usize,
                format!("map-slice[fd={fd},index={index}]"),
            ),
            _ => {
                return Err(self.unsupported(pc, "map access through a non-map pointer"));
            }
        };
        let total = ptr.offset + insn_off;
        let limit = len as i64;
        if total < 0 || total + size as i64 > limit {
            let class = if is_write { GapClass::G1 } else { GapClass::G2 };
            return Err(self.viol(
                pc,
                insn,
                class,
                label,
                total,
                size as u32,
                format!("access outside map value bounds (len={limit})"),
                ptr.origin,
            ));
        }
        let map_off = base_off + total;
        if matches!(ptr.region, PtrRegion::MapValue { .. }) && map_off.rem_euclid(size as i64) != 0
        {
            let class = if is_write { GapClass::G1 } else { GapClass::G2 };
            return Err(self.viol(
                pc,
                insn,
                class,
                label,
                map_off,
                size as u32,
                format!("misaligned map value access (width {size})"),
                ptr.origin,
            ));
        }
        self.trace
            .map_accesses
            .insert((fd, index, map_off, size as u32));
        Ok((fd, index, map_off, size))
    }

    fn map_load(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        ptr: Ptr,
        insn_off: i64,
        size: usize,
        sign_extend: bool,
    ) -> R<RtValue> {
        let (fd, index, map_off, _) = self.map_resolve(pc, insn, ptr, insn_off, size, false)?;
        let (raw, uninit) = {
            let cell = self.ensure_cell(fd, index);
            let mut uninit = None;
            for i in 0..size {
                if !cell.defined[map_off as usize + i] {
                    uninit = Some(map_off as usize + i);
                    break;
                }
            }
            let mut raw: u64 = 0;
            if uninit.is_none() {
                for i in 0..size {
                    raw |= (cell.bytes[map_off as usize + i] as u64) << (8 * i);
                }
            }
            (raw, uninit)
        };
        if let Some(i) = uninit {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G5,
                format!("map-value[fd={fd},index={index}]"),
                i as i64,
                1,
                "read of undefined map value byte",
                Origin::Map {
                    fd,
                    index,
                    off: i as i64,
                },
            ));
        }
        let bits = if sign_extend && size < 8 {
            let shift = 64 - 8 * size;
            (((raw << shift) as i64) >> shift) as u64
        } else {
            raw
        };
        Ok(RtValue::Scalar {
            bits,
            defined: true,
            origin: Origin::Map {
                fd,
                index,
                off: map_off,
            },
        })
    }

    fn map_store(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        ptr: Ptr,
        insn_off: i64,
        size: usize,
        value: RtValue,
    ) -> R<()> {
        let (fd, index, map_off, _) = self.map_resolve(pc, insn, ptr, insn_off, size, true)?;
        if let RtValue::Ptr(p) = value
            && !self.cfg.privileged
        {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G3,
                format!("map-value[fd={fd},index={index}]"),
                map_off,
                size as u32,
                "pointer value stored into map memory (pointer leak)",
                p.origin,
            ));
        }
        let bits = value.bits();
        let src = bits.to_le_bytes();
        let too_big = {
            let cell = self.ensure_cell(fd, index);
            if map_off as usize + size > cell.bytes.len() {
                true
            } else {
                cell.bytes[map_off as usize..map_off as usize + size].copy_from_slice(&src[..size]);
                for d in &mut cell.defined[map_off as usize..map_off as usize + size] {
                    *d = true;
                }
                false
            }
        };
        if too_big {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G1,
                format!("map-value[fd={fd},index={index}]"),
                map_off,
                size as u32,
                "store outside map value bounds",
                ptr.origin,
            ));
        }
        Ok(())
    }

    fn ctx_load(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        ptr: Ptr,
        insn_off: i64,
        size: usize,
    ) -> R<RtValue> {
        let field_off_i64 = ptr.offset + insn_off;
        if field_off_i64 < i32::MIN as i64 || field_off_i64 > i32::MAX as i64 {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G2,
                "ctx",
                field_off_i64,
                size as u32,
                "context access offset overflow",
                ptr.origin,
            ));
        }
        let field_off = field_off_i64 as i32;
        // Packet pointer fields: the verifier turns these loads into
        // PTR_TO_PACKET; the runtime hands out packet-relative pointers.
        let skb = matches!(
            self.cfg.prog_type,
            crate::prog_type::ProgType::SocketFilter
                | crate::prog_type::ProgType::SchedCls
                | crate::prog_type::ProgType::SchedAct
                | crate::prog_type::ProgType::CgroupSkb
        );
        if skb && size == 4 {
            if field_off == 76 {
                self.trace.ctx_reads.insert((field_off, size as u32));
                return Ok(RtValue::Ptr(Ptr::new(PtrRegion::Packet, 0)));
            }
            if field_off == 80 {
                self.trace.ctx_reads.insert((field_off, size as u32));
                let end = self.packet.len() as i64;
                return Ok(RtValue::Ptr(Ptr::new(PtrRegion::Packet, end)));
            }
        }
        if matches!(self.cfg.prog_type, crate::prog_type::ProgType::Xdp) && size == 4 {
            if field_off == 0 {
                self.trace.ctx_reads.insert((field_off, size as u32));
                return Ok(RtValue::Ptr(Ptr::new(PtrRegion::Packet, 0)));
            }
            if field_off == 4 {
                self.trace.ctx_reads.insert((field_off, size as u32));
                let end = self.packet.len() as i64;
                return Ok(RtValue::Ptr(Ptr::new(PtrRegion::Packet, end)));
            }
        }
        match crate::ctx::read(self.cfg.prog_type, field_off, size as u32) {
            Ok(crate::ctx::CtxAccess::Scalar) => {
                self.trace.ctx_reads.insert((field_off, size as u32));
                let mut raw: u64 = 0;
                for i in 0..size {
                    let idx = field_off as usize + i;
                    let b = self.input.ctx.get(idx).copied().unwrap_or(0);
                    raw |= (b as u64) << (8 * i);
                }
                Ok(RtValue::Scalar {
                    bits: raw,
                    defined: true,
                    origin: Origin::Ctx {
                        off: field_off,
                        size: size as u32,
                    },
                })
            }
            Ok(crate::ctx::CtxAccess::Pointer(field)) => {
                Err(self.unsupported(pc, format!("ctx pointer field {field} not modeled")))
            }
            Err(crate::ctx::CtxError::Unmodeled(field)) => {
                Err(self.unsupported(pc, format!("ctx field {field} not modeled")))
            }
            Err(crate::ctx::CtxError::Invalid) => Err(self.viol(
                pc,
                insn,
                GapClass::G2,
                "ctx",
                field_off as i64,
                size as u32,
                format!("invalid context access off={field_off} size={size}"),
                Origin::Ctx {
                    off: field_off,
                    size: size as u32,
                },
            )),
        }
    }

    fn packet_load(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        ptr: Ptr,
        insn_off: i64,
        size: usize,
    ) -> R<RtValue> {
        let total = ptr.offset + insn_off;
        if total < 0 || total + size as i64 > self.packet.len() as i64 {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G2,
                "packet",
                total,
                size as u32,
                format!(
                    "packet read outside data..data_end (len={})",
                    self.packet.len()
                ),
                ptr.origin,
            ));
        }
        let t = total as usize;
        let mut raw: u64 = 0;
        for i in 0..size {
            raw |= (self.packet[t + i] as u64) << (8 * i);
        }
        self.trace.packet_accesses.insert((total, size as u32));
        Ok(RtValue::Scalar {
            bits: raw,
            defined: true,
            origin: Origin::Packet,
        })
    }

    fn packet_store(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        ptr: Ptr,
        insn_off: i64,
        size: usize,
        value: RtValue,
    ) -> R<()> {
        let total = ptr.offset + insn_off;
        if total < 0 || total + size as i64 > self.packet.len() as i64 {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G1,
                "packet",
                total,
                size as u32,
                format!(
                    "packet write outside data..data_end (len={})",
                    self.packet.len()
                ),
                ptr.origin,
            ));
        }
        let src = value.bits().to_le_bytes();
        let t = total as usize;
        self.packet[t..t + size].copy_from_slice(&src[..size]);
        self.trace.packet_accesses.insert((total, size as u32));
        Ok(())
    }

    fn ring_load(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        ptr: Ptr,
        insn_off: i64,
        size: usize,
    ) -> R<RtValue> {
        let PtrRegion::Ringbuf { id } = ptr.region else {
            unreachable!()
        };
        let Some(slice) = self.mem.ring.get(id as usize) else {
            return Err(self.unsupported(pc, format!("ringbuf slice {id} missing")));
        };
        if slice.released {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                format!("ringbuf[{id}]"),
                ptr.offset + insn_off,
                size as u32,
                "access to a released ringbuf reservation",
                Origin::Helper { id: 132, pc },
            ));
        }
        let total = ptr.offset + insn_off;
        if total < 0 || total + size as i64 > slice.bytes.len() as i64 {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G2,
                format!("ringbuf[{id}]"),
                total,
                size as u32,
                "ringbuf read outside reservation",
                ptr.origin,
            ));
        }
        let slice = &self.mem.ring[id as usize];
        let t = total as usize;
        let mut raw: u64 = 0;
        for i in 0..size {
            raw |= (slice.bytes[t + i] as u64) << (8 * i);
        }
        Ok(RtValue::Scalar {
            bits: raw,
            defined: true,
            origin: Origin::Pointer,
        })
    }

    fn ring_store(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        ptr: Ptr,
        insn_off: i64,
        size: usize,
        value: RtValue,
    ) -> R<()> {
        let PtrRegion::Ringbuf { id } = ptr.region else {
            unreachable!()
        };
        let total = ptr.offset + insn_off;
        {
            let Some(slice) = self.mem.ring.get(id as usize) else {
                return Err(self.unsupported(pc, format!("ringbuf slice {id} missing")));
            };
            if slice.released {
                return Err(self.viol(
                    pc,
                    insn,
                    GapClass::G4,
                    format!("ringbuf[{id}]"),
                    total,
                    size as u32,
                    "write to a released ringbuf reservation",
                    Origin::Helper { id: 132, pc },
                ));
            }
            if total < 0 || total + size as i64 > slice.bytes.len() as i64 {
                return Err(self.viol(
                    pc,
                    insn,
                    GapClass::G1,
                    format!("ringbuf[{id}]"),
                    total,
                    size as u32,
                    "ringbuf write outside reservation",
                    ptr.origin,
                ));
            }
        }
        let src = value.bits().to_le_bytes();
        let slice = &mut self.mem.ring[id as usize];
        let t = total as usize;
        slice.bytes[t..t + size].copy_from_slice(&src[..size]);
        for d in &mut slice.defined[t..t + size] {
            *d = true;
        }
        Ok(())
    }

    fn load_value(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        base: RtValue,
        insn_off: i64,
        size: usize,
        sign_extend: bool,
    ) -> R<RtValue> {
        match base {
            RtValue::Scalar { bits, .. } => {
                if bits == 0 {
                    Err(self.viol(
                        pc,
                        insn,
                        GapClass::G3,
                        "null",
                        0,
                        size as u32,
                        "null pointer dereference",
                        Origin::Unknown,
                    ))
                } else {
                    Err(self.viol(
                        pc,
                        insn,
                        GapClass::G3,
                        "scalar",
                        bits as i64,
                        size as u32,
                        format!("dereference of scalar value 0x{bits:x}"),
                        Origin::Unknown,
                    ))
                }
            }
            RtValue::Ptr(p) => match p.region {
                PtrRegion::Stack { frame } => self.stack_load(
                    pc,
                    insn,
                    frame,
                    p.offset + insn_off,
                    size,
                    sign_extend,
                    p.origin,
                ),
                PtrRegion::Ctx => self.ctx_load(pc, insn, p, insn_off, size),
                PtrRegion::MapValue { .. } | PtrRegion::MapSlice { .. } => {
                    self.map_load(pc, insn, p, insn_off, size, sign_extend)
                }
                PtrRegion::Packet => self.packet_load(pc, insn, p, insn_off, size),
                PtrRegion::Ringbuf { .. } => self.ring_load(pc, insn, p, insn_off, size),
                PtrRegion::MapObject { fd } => {
                    // Privileged programs may read `struct bpf_map` fields
                    // through a map pointer (`check_ptr_to_map_access` is gated
                    // on allow_ptr_leaks and read-only). Model the field value
                    // as a defined unknown scalar; unprivileged still rejects.
                    if self.cfg.privileged {
                        Ok(RtValue::scalar(0, Origin::Unknown))
                    } else {
                        Err(self.viol(
                            pc,
                            insn,
                            GapClass::G3,
                            format!("map-object[fd={fd}]"),
                            p.offset,
                            size as u32,
                            "dereference of a map object pointer",
                            p.origin,
                        ))
                    }
                }
            },
        }
    }

    fn store_value(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        base: RtValue,
        insn_off: i64,
        size: usize,
        value: RtValue,
    ) -> R<()> {
        match base {
            RtValue::Scalar { bits, .. } => {
                if bits == 0 {
                    Err(self.viol(
                        pc,
                        insn,
                        GapClass::G3,
                        "null",
                        0,
                        size as u32,
                        "store through null pointer",
                        Origin::Unknown,
                    ))
                } else {
                    Err(self.viol(
                        pc,
                        insn,
                        GapClass::G3,
                        "scalar",
                        bits as i64,
                        size as u32,
                        format!("store through scalar value 0x{bits:x}"),
                        Origin::Unknown,
                    ))
                }
            }
            RtValue::Ptr(p) => match p.region {
                PtrRegion::Stack { frame } => {
                    self.stack_store(pc, insn, frame, p.offset + insn_off, size, value, p.origin)
                }
                // Scalar writes to writable context fields (`mark`, `cb`,
                // `priority`, ...) are allowed; read-only fields are rejected
                // by the kernel verifier upstream and never reach a GAP.
                PtrRegion::Ctx => Ok(()),
                PtrRegion::MapValue { .. } | PtrRegion::MapSlice { .. } => {
                    self.map_store(pc, insn, p, insn_off, size, value)
                }
                PtrRegion::Packet => self.packet_store(pc, insn, p, insn_off, size, value),
                PtrRegion::Ringbuf { .. } => self.ring_store(pc, insn, p, insn_off, size, value),
                PtrRegion::MapObject { fd } => Err(self.viol(
                    pc,
                    insn,
                    GapClass::G3,
                    format!("map-object[fd={fd}]"),
                    p.offset,
                    size as u32,
                    "store through a map object pointer",
                    p.origin,
                )),
            },
        }
    }

    // ── instruction execution ──────────────────────────────────────────────

    fn step(&mut self, pc: u32, insn: &BpfInsn) -> R<Step> {
        // an unwinding state may only run an unwind_goto; elsewhere the
        // frame unwinds in turn
        if self.unwound && !matches!(insn, BpfInsn::UnwindGoto { .. }) {
            if self.frames.len() > 1 {
                let ret_pc = self.ret_pc;
                self.return_from_subprog();
                self.unwound = true;
                return Ok(Step::Next(ret_pc));
            }
            let r0 = self.read_reg(pc, insn, 0)?;
            return Ok(Step::Exit(Some(r0.bits())));
        }

        match insn {
            BpfInsn::MovImm { dst, imm } => {
                self.check_reg(pc, *dst)?;
                self.write_reg(*dst, RtValue::scalar(*imm as i64 as u64, Origin::Const));
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::Mov32Imm { dst, imm } => {
                self.check_reg(pc, *dst)?;
                self.write_reg(*dst, RtValue::scalar(*imm as u32 as u64, Origin::Alu32));
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::MovReg { dst, src } => {
                self.check_reg(pc, *dst)?;
                let v = self.read_reg(pc, insn, *src)?;
                self.write_reg(*dst, v);
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::Mov32Reg { dst, src } => {
                self.check_reg(pc, *dst)?;
                let v = self.read_reg(pc, insn, *src)?;
                match v {
                    RtValue::Scalar { bits, .. } => {
                        self.write_reg(*dst, RtValue::scalar(bits as u32 as u64, Origin::Alu32));
                        Ok(Step::Next(pc + 1))
                    }
                    RtValue::Ptr(p) => {
                        if self.cfg.privileged {
                            // kernel allow_ptr_leaks: partial copy of a
                            // pointer becomes an unknown scalar
                            self.write_reg(
                                *dst,
                                RtValue::scalar(p.bits() as u32 as u64, Origin::Alu32),
                            );
                            Ok(Step::Next(pc + 1))
                        } else {
                            Err(self.viol(
                                pc,
                                insn,
                                GapClass::G3,
                                p.region_name(),
                                p.offset,
                                4,
                                "32-bit move of a pointer truncates provenance into a scalar",
                                p.origin,
                            ))
                        }
                    }
                }
            }
            BpfInsn::LdImm64 { dst, imm } => {
                self.check_reg(pc, *dst)?;
                self.write_reg(*dst, RtValue::scalar(*imm, Origin::Const));
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::LdImm64Second { .. } => Ok(Step::Next(pc + 1)),
            BpfInsn::LdMapFd { dst, fd, .. } => {
                self.check_reg(pc, *dst)?;
                self.write_reg(
                    *dst,
                    RtValue::Ptr(Ptr::new(PtrRegion::MapObject { fd: *fd }, 0)),
                );
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::LdMapValue {
                dst, fd, offset, ..
            } => {
                self.check_reg(pc, *dst)?;
                self.write_reg(
                    *dst,
                    RtValue::Ptr(Ptr::new(
                        PtrRegion::MapValue { fd: *fd, index: 0 },
                        *offset as i64,
                    )),
                );
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::LdMem {
                dst,
                base,
                offset,
                size,
                sign_extend,
            } => {
                self.check_reg(pc, *dst)?;
                let b = self.read_reg(pc, insn, *base)?;
                let v = self.load_value(pc, insn, b, *offset as i64, size.bytes(), *sign_extend)?;
                self.write_reg(*dst, v);
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::StMem {
                src,
                base,
                offset,
                size,
            } => {
                let b = self.read_reg(pc, insn, *base)?;
                let v = self.read_reg(pc, insn, *src)?;
                self.store_value(pc, insn, b, *offset as i64, size.bytes(), v)?;
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::StMemImm {
                imm,
                base,
                offset,
                size,
            } => {
                let b = self.read_reg(pc, insn, *base)?;
                let v = RtValue::scalar(*imm as i64 as u64, Origin::Const);
                self.store_value(pc, insn, b, *offset as i64, size.bytes(), v)?;
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::Atomic {
                dst,
                src,
                offset,
                size,
                op,
                fetch,
            } => {
                let b = self.read_reg(pc, insn, *dst)?;
                let s_val = self.read_reg(pc, insn, *src)?;
                let s_bits = match s_val {
                    RtValue::Scalar { bits, .. } => bits,
                    RtValue::Ptr(p) => {
                        if self.cfg.privileged {
                            // allow_ptr_leaks: pointer stored/compared as bits
                            p.bits()
                        } else {
                            return Err(self.viol(
                                pc,
                                insn,
                                GapClass::G3,
                                p.region_name(),
                                p.offset,
                                8,
                                "pointer operand of atomic operation leaks address into memory",
                                p.origin,
                            ));
                        }
                    }
                };
                let comparand = if *op == crate::insn::AtomicOp::Cmpxchg {
                    match self.read_reg(pc, insn, 0)? {
                        RtValue::Scalar { bits, .. } => Some(bits),
                        RtValue::Ptr(p) => {
                            if self.cfg.privileged {
                                Some(p.bits())
                            } else {
                                return Err(self.viol(
                                    pc,
                                    insn,
                                    GapClass::G3,
                                    p.region_name(),
                                    p.offset,
                                    8,
                                    "pointer used as cmpxchg comparand leaks address into memory",
                                    p.origin,
                                ));
                            }
                        }
                    }
                } else {
                    None
                };
                let old = self.load_value(pc, insn, b, *offset as i64, size.bytes(), false)?;
                let old_bits = old.bits();

                // The value written back to memory. `Xchg` and a matching
                // `Cmpxchg` write the source operand as-is (preserving
                // pointer provenance under allow_ptr_leaks); arithmetic ops
                // and a non-matching `Cmpxchg` (which does not write at all)
                // stay scalar.
                let mut write: Option<RtValue> = None;
                match op {
                    crate::insn::AtomicOp::Add => {
                        write = Some(RtValue::scalar(
                            old_bits.wrapping_add(s_bits),
                            Origin::Stack,
                        ))
                    }
                    crate::insn::AtomicOp::Or => {
                        write = Some(RtValue::scalar(old_bits | s_bits, Origin::Stack))
                    }
                    crate::insn::AtomicOp::And => {
                        write = Some(RtValue::scalar(old_bits & s_bits, Origin::Stack))
                    }
                    crate::insn::AtomicOp::Xor => {
                        write = Some(RtValue::scalar(old_bits ^ s_bits, Origin::Stack))
                    }
                    crate::insn::AtomicOp::Xchg => write = Some(s_val),
                    crate::insn::AtomicOp::Cmpxchg => {
                        if Some(old_bits) == comparand {
                            write = Some(s_val);
                        }
                    }
                }
                if let Some(value) = write {
                    self.store_value(pc, insn, b, *offset as i64, size.bytes(), value)?;
                }
                if *op == crate::insn::AtomicOp::Cmpxchg {
                    self.write_reg(0, old);
                } else if *fetch {
                    let fetched = match old {
                        RtValue::Ptr(_) if self.cfg.privileged => old,
                        _ => RtValue::scalar(old_bits, Origin::Stack),
                    };
                    self.write_reg(*src, fetched);
                }
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::LdAbs { size, imm } => {
                let v = self.legacy_packet_load(*imm as i64, size.bytes());
                self.write_reg(0, v);
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::LdInd { src, size, imm } => {
                let (s, _) = self.read_scalar(pc, insn, *src)?;
                let off = *imm as i64 + (s as u32 as i64);
                let v = self.legacy_packet_load(off, size.bytes());
                self.write_reg(0, v);
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::Jmp { offset } => Ok(Step::Next(branch_target(pc, *offset))),
            BpfInsn::Jeq { dst, src, offset } => {
                self.cond_reg(pc, insn, *dst, *src, *offset, CmpOp::Eq)
            }
            BpfInsn::Jne { dst, src, offset } => {
                self.cond_reg(pc, insn, *dst, *src, *offset, CmpOp::Ne)
            }
            BpfInsn::Jgt { dst, src, offset } => {
                self.cond_reg(pc, insn, *dst, *src, *offset, CmpOp::Ugt)
            }
            BpfInsn::Jge { dst, src, offset } => {
                self.cond_reg(pc, insn, *dst, *src, *offset, CmpOp::Uge)
            }
            BpfInsn::Jlt { dst, src, offset } => {
                self.cond_reg(pc, insn, *dst, *src, *offset, CmpOp::Ult)
            }
            BpfInsn::Jle { dst, src, offset } => {
                self.cond_reg(pc, insn, *dst, *src, *offset, CmpOp::Ule)
            }
            BpfInsn::Jsgt { dst, src, offset } => {
                self.cond_reg(pc, insn, *dst, *src, *offset, CmpOp::Sgt)
            }
            BpfInsn::Jsge { dst, src, offset } => {
                self.cond_reg(pc, insn, *dst, *src, *offset, CmpOp::Sge)
            }
            BpfInsn::Jslt { dst, src, offset } => {
                self.cond_reg(pc, insn, *dst, *src, *offset, CmpOp::Slt)
            }
            BpfInsn::Jsle { dst, src, offset } => {
                self.cond_reg(pc, insn, *dst, *src, *offset, CmpOp::Sle)
            }
            BpfInsn::JeqImm { dst, imm, offset } => {
                self.cond_imm(pc, insn, *dst, *imm, *offset, CmpOp::Eq)
            }
            BpfInsn::JneImm { dst, imm, offset } => {
                self.cond_imm(pc, insn, *dst, *imm, *offset, CmpOp::Ne)
            }
            BpfInsn::JgtImm { dst, imm, offset } => {
                self.cond_imm(pc, insn, *dst, *imm, *offset, CmpOp::Ugt)
            }
            BpfInsn::JgeImm { dst, imm, offset } => {
                self.cond_imm(pc, insn, *dst, *imm, *offset, CmpOp::Uge)
            }
            BpfInsn::JltImm { dst, imm, offset } => {
                self.cond_imm(pc, insn, *dst, *imm, *offset, CmpOp::Ult)
            }
            BpfInsn::JleImm { dst, imm, offset } => {
                self.cond_imm(pc, insn, *dst, *imm, *offset, CmpOp::Ule)
            }
            BpfInsn::JsgtImm { dst, imm, offset } => {
                self.cond_imm(pc, insn, *dst, *imm, *offset, CmpOp::Sgt)
            }
            BpfInsn::JsgeImm { dst, imm, offset } => {
                self.cond_imm(pc, insn, *dst, *imm, *offset, CmpOp::Sge)
            }
            BpfInsn::JsltImm { dst, imm, offset } => {
                self.cond_imm(pc, insn, *dst, *imm, *offset, CmpOp::Slt)
            }
            BpfInsn::JsleImm { dst, imm, offset } => {
                self.cond_imm(pc, insn, *dst, *imm, *offset, CmpOp::Sle)
            }
            BpfInsn::Jset { dst, src, offset } => {
                let a = self.read_bits_allow_ptr_leaks(pc, insn, *dst)?;
                let b = self.read_bits_allow_ptr_leaks(pc, insn, *src)?;
                let taken = (a.0 & b.0) != 0;
                Ok(Step::Next(if taken {
                    branch_target(pc, *offset)
                } else {
                    pc + 1
                }))
            }
            BpfInsn::JsetImm { dst, imm, offset } => {
                let a = self.read_bits_allow_ptr_leaks(pc, insn, *dst)?;
                let taken = (a.0 & (*imm as i64 as u64)) != 0;
                Ok(Step::Next(if taken {
                    branch_target(pc, *offset)
                } else {
                    pc + 1
                }))
            }
            BpfInsn::Jmp32 {
                dst,
                src,
                imm,
                offset,
                op,
            } => {
                let a = self.read_bits_allow_ptr_leaks(pc, insn, *dst)?;
                let b = match (src, imm) {
                    (Some(src), _) => self.read_bits_allow_ptr_leaks(pc, insn, *src)?.0,
                    (_, Some(imm)) => *imm as i64 as u64,
                    _ => unreachable!("Jmp32 carries one operand"),
                };
                let taken = eval_cmp32(*op, a.0 as u32, b as u32);
                Ok(Step::Next(if taken {
                    branch_target(pc, *offset)
                } else {
                    pc + 1
                }))
            }
            BpfInsn::Call { imm } => {
                let result = self.do_call(pc, insn, *imm)?;
                // argument registers are scratch
                for reg in 1..=5 {
                    self.regs[reg] = None;
                }
                self.regs[0] = Some(result);
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::CallSub { offset } => {
                let target = pc as i64 + 1 + *offset as i64;
                if target < 0 || target as usize >= self.prog.len() {
                    return Err(self.unsupported(pc, "subprogram call target out of range"));
                }
                if self.frames.len() >= MAX_CALL_FRAMES {
                    return Err(self.unsupported(pc, "maximum subprogram call depth exceeded"));
                }
                let args = [
                    self.regs[1],
                    self.regs[2],
                    self.regs[3],
                    self.regs[4],
                    self.regs[5],
                ];
                self.saved.push(SavedRegs {
                    regs: self.regs,
                    ret_pc: self.ret_pc,
                    unwound: self.unwound,
                });
                self.ret_pc = pc + 1;
                self.frames.push(StackFrame::new());
                let frame = self.curframe();
                self.regs = [None; NUM_REGS];
                for (i, arg) in args.into_iter().enumerate() {
                    self.regs[1 + i] = arg;
                }
                self.regs[10] = Some(RtValue::Ptr(Ptr::new(PtrRegion::Stack { frame }, 0)));
                Ok(Step::Next(target as u32))
            }
            BpfInsn::CallKfunc { .. } => Err(self.unsupported(pc, "kfunc call not modeled")),
            BpfInsn::Exit | BpfInsn::UnwindExit => self.do_exit(pc, insn),
            BpfInsn::UnwindGoto { offset } => {
                if self.unwound {
                    self.unwound = false;
                    Ok(Step::Next(branch_target(pc, *offset)))
                } else {
                    Ok(Step::Next(pc + 1))
                }
            }
            BpfInsn::AddImm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Add, AluWidth::W64)
            }
            BpfInsn::SubImm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Sub, AluWidth::W64)
            }
            BpfInsn::AndImm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::And, AluWidth::W64)
            }
            BpfInsn::OrImm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Or, AluWidth::W64)
            }
            BpfInsn::XorImm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Xor, AluWidth::W64)
            }
            BpfInsn::LshImm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Lsh, AluWidth::W64)
            }
            BpfInsn::RshImm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Rsh, AluWidth::W64)
            }
            BpfInsn::ArshImm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Arsh, AluWidth::W64)
            }
            BpfInsn::Add32Imm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Add, AluWidth::W32)
            }
            BpfInsn::Sub32Imm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Sub, AluWidth::W32)
            }
            BpfInsn::And32Imm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::And, AluWidth::W32)
            }
            BpfInsn::Or32Imm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Or, AluWidth::W32)
            }
            BpfInsn::Xor32Imm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Xor, AluWidth::W32)
            }
            BpfInsn::Lsh32Imm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Lsh, AluWidth::W32)
            }
            BpfInsn::Rsh32Imm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Rsh, AluWidth::W32)
            }
            BpfInsn::Arsh32Imm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Arsh, AluWidth::W32)
            }
            BpfInsn::AddReg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Add, AluWidth::W64)
            }
            BpfInsn::SubReg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Sub, AluWidth::W64)
            }
            BpfInsn::AndReg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::And, AluWidth::W64)
            }
            BpfInsn::OrReg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Or, AluWidth::W64)
            }
            BpfInsn::XorReg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Xor, AluWidth::W64)
            }
            BpfInsn::LshReg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Lsh, AluWidth::W64)
            }
            BpfInsn::RshReg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Rsh, AluWidth::W64)
            }
            BpfInsn::ArshReg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Arsh, AluWidth::W64)
            }
            BpfInsn::Add32Reg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Add, AluWidth::W32)
            }
            BpfInsn::Sub32Reg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Sub, AluWidth::W32)
            }
            BpfInsn::And32Reg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::And, AluWidth::W32)
            }
            BpfInsn::Or32Reg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Or, AluWidth::W32)
            }
            BpfInsn::Xor32Reg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Xor, AluWidth::W32)
            }
            BpfInsn::Lsh32Reg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Lsh, AluWidth::W32)
            }
            BpfInsn::Rsh32Reg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Rsh, AluWidth::W32)
            }
            BpfInsn::Arsh32Reg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Arsh, AluWidth::W32)
            }
            BpfInsn::MulImm { dst, imm, high } => {
                self.mul_high(pc, insn, *dst, Some(*imm), None, *high)
            }
            BpfInsn::MulReg { dst, src, high } => {
                self.mul_high(pc, insn, *dst, None, Some(*src), *high)
            }
            BpfInsn::DivImm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Div, AluWidth::W64)
            }
            BpfInsn::ModImm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Mod, AluWidth::W64)
            }
            BpfInsn::DivReg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Div, AluWidth::W64)
            }
            BpfInsn::ModReg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Mod, AluWidth::W64)
            }
            BpfInsn::Mul32Imm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Mul, AluWidth::W32)
            }
            BpfInsn::Mul32Reg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Mul, AluWidth::W32)
            }
            BpfInsn::Div32Imm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Div, AluWidth::W32)
            }
            BpfInsn::Div32Reg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Div, AluWidth::W32)
            }
            BpfInsn::Mod32Imm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Mod, AluWidth::W32)
            }
            BpfInsn::Mod32Reg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Mod, AluWidth::W32)
            }
            BpfInsn::Neg { dst } => self.alu_neg(pc, insn, *dst, AluWidth::W64),
            BpfInsn::Neg32 { dst } => self.alu_neg(pc, insn, *dst, AluWidth::W32),
        }
    }

    fn legacy_packet_load(&mut self, off: i64, size: usize) -> RtValue {
        // legacy LD_ABS/LD_IND are bounds-checked by the kernel helper at
        // runtime (out-of-bounds reads return 0, never a memory fault)
        if off < 0 || off + size as i64 > self.packet.len() as i64 {
            return RtValue::scalar(0, Origin::Packet);
        }
        let t = off as usize;
        let mut raw: u64 = 0;
        for i in 0..size {
            raw |= (self.packet[t + i] as u64) << (8 * i);
        }
        self.trace.packet_accesses.insert((off, size as u32));
        RtValue::scalar(raw, Origin::Packet)
    }

    fn cond_reg(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        dst: u8,
        src: u8,
        offset: i16,
        op: CmpOp,
    ) -> R<Step> {
        let a = self.read_reg(pc, insn, dst)?;
        let b = self.read_reg(pc, insn, src)?;
        // pointer vs scalar comparisons are modeled by their synthetic
        // addresses (the kernel restricts them per privilege rules)
        let taken = eval_cmp64(op, a.bits(), b.bits());
        Ok(Step::Next(if taken {
            branch_target(pc, offset)
        } else {
            pc + 1
        }))
    }

    fn cond_imm(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        dst: u8,
        imm: i32,
        offset: i16,
        op: CmpOp,
    ) -> R<Step> {
        let a = self.read_reg(pc, insn, dst)?;
        let b = imm as i64 as u64;
        // pointer vs 0 is a null check; other pointer/immediate compares
        // use the synthetic address
        let taken = eval_cmp64(op, a.bits(), b);
        Ok(Step::Next(if taken {
            branch_target(pc, offset)
        } else {
            pc + 1
        }))
    }

    fn do_exit(&mut self, pc: u32, insn: &BpfInsn) -> R<Step> {
        if self.frames.len() > 1 {
            // callee must not return its own stack pointer to the caller
            if let Some(RtValue::Ptr(Ptr {
                region: PtrRegion::Stack { frame },
                ..
            })) = self.regs[0]
                && frame == self.curframe()
            {
                return Err(self.viol(
                    pc,
                    insn,
                    GapClass::G3,
                    format!("stack[frame={frame}]"),
                    0,
                    8,
                    "subprogram returns a pointer to its own stack frame",
                    Origin::Pointer,
                ));
            }
            let ret = self.regs[0];
            let ret_pc = self.ret_pc;
            let saved = self.saved.pop().expect("call depth tracked by frames");
            self.frames.pop();
            self.regs = saved.regs;
            self.ret_pc = saved.ret_pc;
            self.unwound = saved.unwound;
            if matches!(insn, BpfInsn::UnwindExit) {
                self.unwound = true;
            }
            self.regs[0] = ret;
            for r in 1..=5 {
                self.regs[r] = None;
            }
            return Ok(Step::Next(ret_pc));
        }
        // outermost exit: R0 must be defined. A pointer returned as the
        // program return value is a leak only for unprivileged programs;
        // the privileged verifier allows it (allow_ptr_leaks).
        let r0 = self.read_reg(pc, insn, 0)?;
        if r0.is_ptr() && !self.cfg.privileged {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G3,
                "exit",
                0,
                8,
                "pointer returned as the program return value",
                Origin::Pointer,
            ));
        }
        Ok(Step::Exit(Some(r0.bits())))
    }

    fn return_from_subprog(&mut self) {
        let ret = self.regs[0];
        let saved = self.saved.pop().expect("call depth tracked by frames");
        self.frames.pop();
        self.regs = saved.regs;
        self.ret_pc = saved.ret_pc;
        self.unwound = saved.unwound;
        self.regs[0] = ret;
        for r in 1..=5 {
            self.regs[r] = None;
        }
    }

    fn alu_imm(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        dst: u8,
        imm: i32,
        op: AluOp,
        width: AluWidth,
    ) -> R<Step> {
        self.check_reg(pc, dst)?;
        let v = self.read_reg(pc, insn, dst)?;
        match v {
            RtValue::Scalar { bits, origin, .. } => {
                let result = alu_value(op, width, bits, imm as i64 as u64);
                let new_origin = if width == AluWidth::W32 {
                    Origin::Alu32
                } else {
                    origin
                };
                self.write_reg(dst, RtValue::scalar(result, new_origin));
                Ok(Step::Next(pc + 1))
            }
            RtValue::Ptr(p) => {
                if width == AluWidth::W64 && matches!(op, AluOp::Add | AluOp::Sub) {
                    let delta = imm as i64;
                    let offset = if op == AluOp::Add {
                        p.offset.wrapping_add(delta)
                    } else {
                        p.offset.wrapping_sub(delta)
                    };
                    self.write_reg(dst, RtValue::Ptr(Ptr { offset, ..p }));
                    return Ok(Step::Next(pc + 1));
                }
                if self.cfg.privileged {
                    // allow_ptr_leaks: only 64-bit add/sub keep a pointer;
                    // any other op (and any ALU32 op) makes an unknown scalar
                    let result = alu_value(op, width, p.bits(), imm as i64 as u64);
                    let new_origin = if width == AluWidth::W32 {
                        Origin::Alu32
                    } else {
                        Origin::Unknown
                    };
                    self.write_reg(dst, RtValue::scalar(result, new_origin));
                    return Ok(Step::Next(pc + 1));
                }
                Err(self.viol(
                    pc,
                    insn,
                    GapClass::G3,
                    p.region_name(),
                    p.offset,
                    8,
                    format!("invalid pointer arithmetic ({op:?}) on r{dst}"),
                    p.origin,
                ))
            }
        }
    }

    fn alu_reg(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        dst: u8,
        src: u8,
        op: AluOp,
        width: AluWidth,
    ) -> R<Step> {
        self.check_reg(pc, dst)?;
        let d = self.read_reg(pc, insn, dst)?;
        let s = self.read_reg(pc, insn, src)?;
        match (d, s) {
            (
                RtValue::Scalar {
                    bits: db,
                    origin: do_origin,
                    ..
                },
                RtValue::Scalar {
                    bits: sb,
                    origin: so_origin,
                    ..
                },
            ) => {
                let result = alu_value(op, width, db, sb);
                let new_origin = if width == AluWidth::W32 {
                    Origin::Alu32
                } else if do_origin == Origin::Const {
                    so_origin
                } else {
                    do_origin
                };
                self.write_reg(dst, RtValue::scalar(result, new_origin));
                Ok(Step::Next(pc + 1))
            }
            (RtValue::Ptr(p), RtValue::Scalar { bits, origin, .. }) => {
                if width == AluWidth::W64 && matches!(op, AluOp::Add | AluOp::Sub) {
                    let delta = bits as i64;
                    let offset = if op == AluOp::Add {
                        p.offset.wrapping_add(delta)
                    } else {
                        p.offset.wrapping_sub(delta)
                    };
                    let new_origin = if origin == Origin::Alu32 {
                        Origin::Alu32
                    } else {
                        p.origin
                    };
                    self.write_reg(
                        dst,
                        RtValue::Ptr(Ptr {
                            offset,
                            origin: new_origin,
                            ..p
                        }),
                    );
                    return Ok(Step::Next(pc + 1));
                }
                if self.cfg.privileged {
                    let result = alu_value(op, width, p.bits(), bits);
                    let new_origin = if width == AluWidth::W32 {
                        Origin::Alu32
                    } else {
                        Origin::Unknown
                    };
                    self.write_reg(dst, RtValue::scalar(result, new_origin));
                    return Ok(Step::Next(pc + 1));
                }
                Err(self.viol(
                    pc,
                    insn,
                    GapClass::G3,
                    p.region_name(),
                    p.offset,
                    8,
                    format!("invalid pointer arithmetic ({op:?})"),
                    p.origin,
                ))
            }
            (RtValue::Scalar { bits, origin, .. }, RtValue::Ptr(p)) => {
                if width == AluWidth::W64 && op == AluOp::Add {
                    let offset = p.offset.wrapping_add(bits as i64);
                    let new_origin = if origin == Origin::Alu32 {
                        Origin::Alu32
                    } else {
                        p.origin
                    };
                    self.write_reg(
                        dst,
                        RtValue::Ptr(Ptr {
                            offset,
                            origin: new_origin,
                            ..p
                        }),
                    );
                    return Ok(Step::Next(pc + 1));
                }
                // scalar - pointer stays rejected even privileged
                // (`adjust_ptr_min_max_vals` BPF_SUB dst != ptr arm).
                if self.cfg.privileged && !(width == AluWidth::W64 && op == AluOp::Sub) {
                    let result = alu_value(op, width, bits, p.bits());
                    let new_origin = if width == AluWidth::W32 {
                        Origin::Alu32
                    } else {
                        Origin::Unknown
                    };
                    self.write_reg(dst, RtValue::scalar(result, new_origin));
                    return Ok(Step::Next(pc + 1));
                }
                Err(self.viol(
                    pc,
                    insn,
                    GapClass::G3,
                    p.region_name(),
                    p.offset,
                    8,
                    format!("invalid commutative pointer arithmetic ({op:?})"),
                    p.origin,
                ))
            }
            (RtValue::Ptr(a), RtValue::Ptr(b)) => {
                if self.cfg.privileged {
                    // combining two pointers by any ALU op yields an
                    // arbitrary scalar under allow_ptr_leaks
                    let result = alu_value(op, width, a.bits(), b.bits());
                    let new_origin = if width == AluWidth::W32 {
                        Origin::Alu32
                    } else {
                        Origin::Unknown
                    };
                    self.write_reg(dst, RtValue::scalar(result, new_origin));
                    Ok(Step::Next(pc + 1))
                } else {
                    Err(self.viol(
                        pc,
                        insn,
                        GapClass::G3,
                        a.region_name(),
                        a.offset,
                        8,
                        format!("invalid pointer-pointer operation ({op:?})"),
                        a.origin,
                    ))
                }
            }
        }
    }

    fn alu_neg(&mut self, pc: u32, insn: &BpfInsn, dst: u8, width: AluWidth) -> R<Step> {
        self.check_reg(pc, dst)?;
        let v = self.read_reg(pc, insn, dst)?;
        match v {
            RtValue::Scalar { bits, .. } => {
                let result = alu_value(AluOp::Neg, width, bits, 0);
                let origin = if width == AluWidth::W32 {
                    Origin::Alu32
                } else {
                    Origin::Unknown
                };
                self.write_reg(dst, RtValue::scalar(result, origin));
                Ok(Step::Next(pc + 1))
            }
            RtValue::Ptr(p) => {
                if self.cfg.privileged {
                    let result = alu_value(AluOp::Neg, width, p.bits(), 0);
                    let origin = if width == AluWidth::W32 {
                        Origin::Alu32
                    } else {
                        Origin::Unknown
                    };
                    self.write_reg(dst, RtValue::scalar(result, origin));
                    return Ok(Step::Next(pc + 1));
                }
                Err(self.viol(
                    pc,
                    insn,
                    GapClass::G3,
                    p.region_name(),
                    p.offset,
                    8,
                    "negation of a pointer value",
                    p.origin,
                ))
            }
        }
    }

    fn mul_high(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        dst: u8,
        imm: Option<i32>,
        src: Option<u8>,
        high: MulHigh,
    ) -> R<Step> {
        self.check_reg(pc, dst)?;
        let (a, a_origin) = self.read_bits_allow_ptr_leaks(pc, insn, dst)?;
        let (b, b_origin) = match (imm, src) {
            (Some(imm), _) => (imm as i64 as u64, Origin::Const),
            (_, Some(src)) => self.read_bits_allow_ptr_leaks(pc, insn, src)?,
            _ => unreachable!(),
        };
        let result = match high {
            MulHigh::Low => a.wrapping_mul(b),
            MulHigh::UnsignedHigh => ((u128::from(a) * u128::from(b)) >> 64) as u64,
            MulHigh::SignedHigh => (((a as i64 as i128) * (b as i64 as i128)) >> 64) as u64,
        };
        let origin = if a_origin == Origin::Const {
            b_origin
        } else {
            a_origin
        };
        self.write_reg(dst, RtValue::scalar(result, origin));
        Ok(Step::Next(pc + 1))
    }

    // ── helper dispatch ────────────────────────────────────────────────────

    fn next_helper_scalar(&mut self, id: i32, pc: u32) -> RtValue {
        let idx = self.scalar_cursor;
        self.scalar_cursor += 1;
        let v = self
            .input
            .helper_scalars
            .get(idx)
            .copied()
            .unwrap_or(match idx % 3 {
                0 => 0,
                1 => 1,
                _ => u64::MAX,
            });
        RtValue::scalar(v, Origin::Helper { id, pc })
    }

    fn next_decision(&mut self) -> u64 {
        let idx = self.decision_cursor;
        self.decision_cursor += 1;
        self.input.decisions.get(idx).copied().unwrap_or(0)
    }

    fn check_arg(&mut self, pc: u32, insn: &BpfInsn, id: i32, expected: ArgType, reg: u8) -> R<()> {
        let v = self.read_reg(pc, insn, reg)?;
        let ok = match expected {
            ArgType::PtrToMap => matches!(
                v,
                RtValue::Ptr(Ptr {
                    region: PtrRegion::MapObject { .. },
                    ..
                })
            ),
            ArgType::PtrToStack => matches!(
                v,
                RtValue::Ptr(Ptr {
                    region: PtrRegion::Stack { .. },
                    ..
                })
            ),
            ArgType::PtrToMapValue => matches!(
                v,
                RtValue::Ptr(Ptr {
                    region: PtrRegion::MapValue { .. },
                    ..
                })
            ),
            ArgType::PtrToMem => matches!(
                v,
                RtValue::Ptr(Ptr {
                    region: PtrRegion::Ringbuf { .. } | PtrRegion::MapSlice { .. },
                    ..
                })
            ),
            ArgType::PtrToDynptr => match v {
                RtValue::Ptr(Ptr {
                    region: PtrRegion::Stack { frame },
                    offset,
                    ..
                }) => {
                    // dynptr_from_mem (197) takes the uninitialized output
                    // slot in R4; the other dynptr helpers require an
                    // already initialized slot
                    (id == 197 && reg == 4) || self.mem.dynptrs.contains_key(&(frame, offset))
                }
                _ => false,
            },
            // Kernel ARG_ANYTHING accepts a pointer under allow_ptr_leaks
            // (`__is_pointer_value` returns false when ptr leaks are allowed);
            // scalar args with size/const constraints still reject it in the
            // kernel, and guest confirmation filters those.
            ArgType::Scalar => {
                matches!(v, RtValue::Scalar { .. })
                    || (self.cfg.privileged && matches!(v, RtValue::Ptr(_)))
            }
            ArgType::PtrToBtf => false,
        };
        if !ok {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                "helper-arg",
                reg as i64,
                8,
                format!("helper {id} argument r{reg} has the wrong runtime type"),
                Origin::Unknown,
            ));
        }
        Ok(())
    }

    fn map_arg(&mut self, pc: u32, insn: &BpfInsn, id: i32, reg: u8) -> R<(u32, MapInfo)> {
        let v = self.read_reg(pc, insn, reg)?;
        let RtValue::Ptr(Ptr {
            region: PtrRegion::MapObject { fd },
            ..
        }) = v
        else {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                "helper-arg",
                reg as i64,
                8,
                format!("helper {id} argument r{reg} is not a map pointer"),
                Origin::Unknown,
            ));
        };
        let Some(info) = self.cfg.maps.get(&fd).copied() else {
            return Err(self.unsupported(pc, format!("unknown map fd {fd}")));
        };
        Ok((fd, info))
    }

    fn helper_result(
        &mut self,
        pc: u32,
        id: i32,
        proto: &crate::helper::HelperPrototype,
    ) -> R<RtValue> {
        match proto.return_type {
            crate::state::RegState::Scalar(bounds) if bounds.is_constant() => Ok(RtValue::scalar(
                bounds.smin as u64,
                Origin::Helper { id, pc },
            )),
            crate::state::RegState::Scalar(_) => Ok(self.next_helper_scalar(id, pc)),
            _ => Err(self.unsupported(pc, format!("helper {id} pointer return not modeled"))),
        }
    }

    fn do_call(&mut self, pc: u32, insn: &BpfInsn, id: i32) -> R<RtValue> {
        self.trace.helper_calls.push((pc, id));
        let Some(proto) = helper_prototype(id) else {
            return Err(self.unsupported(pc, format!("unknown helper {id}")));
        };
        let args: &[ArgType] = proto.args;
        for (i, expected) in args.iter().enumerate() {
            self.check_arg(pc, insn, id, *expected, (i + 1) as u8)?;
        }
        match id {
            1 => self.helper_map_lookup(pc, insn),
            2 => self.helper_map_update(pc, insn),
            3 => self.helper_map_delete(pc, insn),
            131 => self.helper_ringbuf_reserve(pc, insn),
            132 | 133 => self.helper_ringbuf_release(pc, insn, id),
            197 => self.helper_dynptr_from_mem(pc, insn),
            201 => self.helper_dynptr_read(pc, insn),
            202 => self.helper_dynptr_write(pc, insn),
            203 => self.helper_dynptr_data(pc, insn),
            _ => self.helper_result(pc, id, proto),
        }
    }

    fn helper_map_lookup(&mut self, pc: u32, insn: &BpfInsn) -> R<RtValue> {
        let (fd, info) = self.map_arg(pc, insn, 1, 1)?;
        let key_val = self.read_reg(pc, insn, 2)?;
        let key_bytes =
            self.read_stack_bytes(pc, insn, key_val, info.key_size as usize, "map key")?;
        let index = bytes_to_u64(&key_bytes);
        let decision = self.next_decision();
        let miss = decision & 1 != 0;
        if miss || index >= info.max_entries as u64 {
            Ok(RtValue::scalar(0, Origin::Helper { id: 1, pc }))
        } else {
            // ensure the entry exists so the read is recorded
            let _ = self.ensure_cell(fd, index);
            Ok(RtValue::Ptr(Ptr::new(PtrRegion::MapValue { fd, index }, 0)))
        }
    }

    fn helper_map_update(&mut self, pc: u32, insn: &BpfInsn) -> R<RtValue> {
        let (fd, info) = self.map_arg(pc, insn, 2, 1)?;
        let key_val = self.read_reg(pc, insn, 2)?;
        let key_bytes =
            self.read_stack_bytes(pc, insn, key_val, info.key_size as usize, "map key")?;
        let index = bytes_to_u64(&key_bytes);
        let value_val = self.read_reg(pc, insn, 3)?;
        let value_bytes =
            self.read_stack_bytes(pc, insn, value_val, info.value_size as usize, "map value")?;
        let _flags = self.read_bits_allow_ptr_leaks(pc, insn, 4)?;
        let decision = self.next_decision();
        if decision & 1 != 0 || index >= info.max_entries as u64 {
            return Ok(RtValue::scalar(
                (-22i64) as u64,
                Origin::Helper { id: 2, pc },
            ));
        }
        let cell = self.ensure_cell(fd, index);
        let n = value_bytes.len().min(cell.bytes.len());
        cell.bytes[..n].copy_from_slice(&value_bytes[..n]);
        for d in &mut cell.defined[..n] {
            *d = true;
        }
        Ok(RtValue::scalar(0, Origin::Helper { id: 2, pc }))
    }

    fn helper_map_delete(&mut self, pc: u32, insn: &BpfInsn) -> R<RtValue> {
        let (_fd, info) = self.map_arg(pc, insn, 3, 1)?;
        let key_val = self.read_reg(pc, insn, 2)?;
        let _key_bytes =
            self.read_stack_bytes(pc, insn, key_val, info.key_size as usize, "map key")?;
        let _ = self.next_decision();
        Ok(self.next_helper_scalar(3, pc))
    }

    fn helper_ringbuf_reserve(&mut self, pc: u32, insn: &BpfInsn) -> R<RtValue> {
        let (fd, info) = self.map_arg(pc, insn, 131, 1)?;
        if info.map_type != crate::env::MapType::Ringbuf {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                format!("map-object[fd={fd}]"),
                0,
                16,
                "ringbuf_reserve called with a non-ringbuf map",
                Origin::Helper { id: 131, pc },
            ));
        }
        let (size, _) = self.read_bits_allow_ptr_leaks(pc, insn, 2)?;
        let _flags = self.read_bits_allow_ptr_leaks(pc, insn, 3)?;
        let decision = self.next_decision();
        if decision & 1 != 0 || size == 0 || size > (1 << 20) {
            return Ok(RtValue::scalar(0, Origin::Helper { id: 131, pc }));
        }
        let len = size as usize;
        let id_slice = self.mem.ring.len() as u32;
        self.mem.ring.push(RingSlice {
            bytes: vec![0u8; len],
            defined: vec![true; len],
            released: false,
        });
        Ok(RtValue::Ptr(Ptr::new(
            PtrRegion::Ringbuf { id: id_slice },
            0,
        )))
    }

    fn helper_ringbuf_release(&mut self, pc: u32, insn: &BpfInsn, id: i32) -> R<RtValue> {
        let v = self.read_reg(pc, insn, 1)?;
        let _flags = self.read_bits_allow_ptr_leaks(pc, insn, 2)?;
        let RtValue::Ptr(Ptr {
            region: PtrRegion::Ringbuf { id: slice_id },
            ..
        }) = v
        else {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                "helper-arg",
                1,
                8,
                format!("ringbuf release helper {id} expects a ringbuf reservation"),
                Origin::Helper { id, pc },
            ));
        };
        let Some(slice) = self.mem.ring.get_mut(slice_id as usize) else {
            return Err(self.unsupported(pc, format!("ringbuf slice {slice_id} missing")));
        };
        if slice.released {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                format!("ringbuf[{slice_id}]"),
                0,
                8,
                "double release of a ringbuf reservation",
                Origin::Helper { id, pc },
            ));
        }
        slice.released = true;
        Ok(RtValue::scalar(0, Origin::Helper { id, pc }))
    }

    fn dynptr_slot(&self, pc: u32, insn: &BpfInsn, reg: u8) -> R<DynptrSlot> {
        let v = self.read_reg(pc, insn, reg)?;
        let RtValue::Ptr(Ptr {
            region: PtrRegion::Stack { frame },
            offset,
            ..
        }) = v
        else {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                "helper-arg",
                reg as i64,
                8,
                "expected a stack pointer to a dynptr slot",
                Origin::Unknown,
            ));
        };
        match self.mem.dynptrs.get(&(frame, offset)) {
            Some(slot) => Ok(*slot),
            None => Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                format!("stack[frame={frame}]"),
                offset,
                16,
                "helper argument is not an initialized dynptr",
                Origin::Unknown,
            )),
        }
    }

    fn helper_dynptr_from_mem(&mut self, pc: u32, insn: &BpfInsn) -> R<RtValue> {
        let data_val = self.read_reg(pc, insn, 1)?;
        let RtValue::Ptr(data) = data_val else {
            return Err(self.unsupported(pc, "dynptr_from_mem data is not a pointer"));
        };
        let (size, _) = self.read_bits_allow_ptr_leaks(pc, insn, 2)?;
        let _flags = self.read_bits_allow_ptr_leaks(pc, insn, 3)?;
        let slot_val = self.read_reg(pc, insn, 4)?;
        let RtValue::Ptr(Ptr {
            region: PtrRegion::Stack { frame },
            offset,
            ..
        }) = slot_val
        else {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                "helper-arg",
                4,
                8,
                "dynptr_from_mem expects a stack pointer for the dynptr slot",
                Origin::Unknown,
            ));
        };
        let (fd, index) = match data.region {
            PtrRegion::MapValue { fd, index } => (fd, index),
            _ => return Err(self.unsupported(pc, "dynptr_from_mem target region not modeled")),
        };
        let value_size = self
            .cfg
            .maps
            .get(&fd)
            .map(|m| m.value_size as i64)
            .unwrap_or(0);
        if data.offset < 0 || data.offset > value_size {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G2,
                format!("map-value[fd={fd},index={index}]"),
                data.offset,
                0,
                "dynptr_from_mem data pointer outside map value",
                data.origin,
            ));
        }
        let available = (value_size - data.offset) as u64;
        if size > available || size > u32::MAX as u64 {
            // the helper fails with -EINVAL at runtime
            return Ok(RtValue::scalar(
                (-22i64) as u64,
                Origin::Helper { id: 197, pc },
            ));
        }
        let slot_ptr = RtValue::Ptr(Ptr::new(PtrRegion::Stack { frame }, offset));
        self.write_stack_bytes(pc, insn, slot_ptr, &[0u8; 16])?;
        self.mem.dynptrs.insert(
            (frame, offset),
            DynptrSlot {
                target: data,
                len: size as u32,
            },
        );
        Ok(RtValue::scalar(0, Origin::Helper { id: 197, pc }))
    }

    fn helper_dynptr_read(&mut self, pc: u32, insn: &BpfInsn) -> R<RtValue> {
        let dst_val = self.read_reg(pc, insn, 1)?;
        let (len, _) = self.read_bits_allow_ptr_leaks(pc, insn, 2)?;
        let slot = self.dynptr_slot(pc, insn, 3)?;
        let (offset, _) = self.read_bits_allow_ptr_leaks(pc, insn, 4)?;
        let _flags = self.read_bits_allow_ptr_leaks(pc, insn, 5)?;
        if offset
            .checked_add(len)
            .is_none_or(|end| end > slot.len as u64)
        {
            return Ok(RtValue::scalar(
                (-22i64) as u64,
                Origin::Helper { id: 201, pc },
            ));
        }
        let len_usize = len as usize;
        let mut bytes = vec![0u8; len_usize];
        let Ptr {
            region,
            offset: target_off,
            ..
        } = slot.target;
        match region {
            PtrRegion::MapValue { fd, index } => {
                let map_off = target_off + offset as i64;
                let cell = self.ensure_cell(fd, index);
                for i in 0..len_usize {
                    bytes[i] = cell.bytes[(map_off as usize) + i];
                }
            }
            _ => return Err(self.unsupported(pc, "dynptr target region not modeled")),
        }
        self.write_stack_bytes(pc, insn, dst_val, &bytes)?;
        Ok(RtValue::scalar(0, Origin::Helper { id: 201, pc }))
    }

    fn helper_dynptr_write(&mut self, pc: u32, insn: &BpfInsn) -> R<RtValue> {
        let slot = self.dynptr_slot(pc, insn, 1)?;
        let (offset, _) = self.read_bits_allow_ptr_leaks(pc, insn, 2)?;
        let src_val = self.read_reg(pc, insn, 3)?;
        let (len, _) = self.read_bits_allow_ptr_leaks(pc, insn, 4)?;
        let _flags = self.read_bits_allow_ptr_leaks(pc, insn, 5)?;
        if offset
            .checked_add(len)
            .is_none_or(|end| end > slot.len as u64)
        {
            return Ok(RtValue::scalar(
                (-22i64) as u64,
                Origin::Helper { id: 202, pc },
            ));
        }
        let bytes = self.read_stack_bytes(pc, insn, src_val, len as usize, "dynptr_write src")?;
        let Ptr {
            region,
            offset: target_off,
            ..
        } = slot.target;
        match region {
            PtrRegion::MapValue { fd, index } => {
                let map_off = (target_off + offset as i64) as usize;
                let cell = self.ensure_cell(fd, index);
                cell.bytes[map_off..map_off + bytes.len()].copy_from_slice(&bytes);
                for d in &mut cell.defined[map_off..map_off + bytes.len()] {
                    *d = true;
                }
            }
            _ => return Err(self.unsupported(pc, "dynptr target region not modeled")),
        }
        Ok(RtValue::scalar(0, Origin::Helper { id: 202, pc }))
    }

    fn helper_dynptr_data(&mut self, pc: u32, insn: &BpfInsn) -> R<RtValue> {
        let slot = self.dynptr_slot(pc, insn, 1)?;
        let (offset, _) = self.read_bits_allow_ptr_leaks(pc, insn, 2)?;
        let (len, _) = self.read_bits_allow_ptr_leaks(pc, insn, 3)?;
        if offset
            .checked_add(len)
            .is_none_or(|end| end > slot.len as u64)
            || len > u32::MAX as u64
        {
            return Ok(RtValue::scalar(0, Origin::Helper { id: 203, pc }));
        }
        let Ptr {
            region,
            offset: target_off,
            ..
        } = slot.target;
        match region {
            PtrRegion::MapValue { fd, index } => Ok(RtValue::Ptr(Ptr::new(
                PtrRegion::MapSlice {
                    fd,
                    index,
                    base: target_off + offset as i64,
                    len: len as u32,
                },
                0,
            ))),
            _ => Err(self.unsupported(pc, "dynptr_data target region not modeled")),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum CmpOp {
    Eq,
    Ne,
    Ugt,
    Uge,
    Ult,
    Ule,
    Sgt,
    Sge,
    Slt,
    Sle,
}

fn eval_cmp64(op: CmpOp, a: u64, b: u64) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::Ugt => a > b,
        CmpOp::Uge => a >= b,
        CmpOp::Ult => a < b,
        CmpOp::Ule => a <= b,
        CmpOp::Sgt => (a as i64) > (b as i64),
        CmpOp::Sge => (a as i64) >= (b as i64),
        CmpOp::Slt => (a as i64) < (b as i64),
        CmpOp::Sle => (a as i64) <= (b as i64),
    }
}

fn eval_cmp32(op: Jmp32Op, a: u32, b: u32) -> bool {
    match op {
        Jmp32Op::Eq => a == b,
        Jmp32Op::Ne => a != b,
        Jmp32Op::Gt => a > b,
        Jmp32Op::Ge => a >= b,
        Jmp32Op::Lt => a < b,
        Jmp32Op::Le => a <= b,
        Jmp32Op::Sgt => (a as i32) > (b as i32),
        Jmp32Op::Sge => (a as i32) >= (b as i32),
        Jmp32Op::Slt => (a as i32) < (b as i32),
        Jmp32Op::Sle => (a as i32) <= (b as i32),
    }
}

fn alu_value(op: AluOp, width: AluWidth, a: u64, b: u64) -> u64 {
    match width {
        AluWidth::W64 => alu_const64(op, a, b),
        AluWidth::W32 => alu_const32(op, a, b),
    }
}

fn bytes_to_u64(bytes: &[u8]) -> u64 {
    let mut raw = 0u64;
    for (i, b) in bytes.iter().take(8).enumerate() {
        raw |= (*b as u64) << (8 * i);
    }
    raw
}
