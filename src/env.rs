// ── BPF program loading and the verification environment ────────────────────

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Result;

use crate::cfg::{
    add_subprog, check_cfg, check_combined_stack_depth, check_combined_stack_depth_with_states,
};
use crate::concrete::{
    ConcreteLimits, ConcreteReport, ConcreteVerdict, check_coverage, render_coverage_report,
    run_concrete_with_maps,
};
use crate::error::{Verdict, VerificationFailure};
use crate::insn::{BpfInsn, decode_program};
use crate::mini::{VerifierLimits, verify_mini_with_states};

/// Default CPU count for the helper-return model (kernel `nr_cpu_ids`,
/// #203). The QEMU kernel-column guests are booted with `smp=1`, so the
/// default matches the campaign/kernel-column environment; set
/// `RV_NR_CPU_IDS` (or the per-binary `--nr-cpu-ids` flag) for a
/// different guest CPU count.
pub const DEFAULT_NR_CPU_IDS: u32 = 1;

/// Parse a CPU count string into a valid `nr_cpu_ids` (`>= 1`).
pub fn parse_nr_cpu_ids(text: &str) -> Option<u32> {
    text.trim().parse::<u32>().ok().filter(|n| *n >= 1)
}

/// The model CPU count from the `RV_NR_CPU_IDS` environment variable,
/// falling back to [`DEFAULT_NR_CPU_IDS`].
pub fn nr_cpu_ids_from_env() -> u32 {
    match std::env::var("RV_NR_CPU_IDS") {
        Ok(v) => parse_nr_cpu_ids(&v).unwrap_or(DEFAULT_NR_CPU_IDS),
        Err(_) => DEFAULT_NR_CPU_IDS,
    }
}

/// Candidate map sidecar paths for a program path, in precedence order:
/// `<path>.maps`, `<path-without-.bin>.maps` (the manifest-id sidecar
/// convention), then `maps.json` in the program's directory (the finding
/// artifact convention, #204).
pub fn maps_sidecar_paths(path: &Path) -> Vec<PathBuf> {
    let mut out = vec![PathBuf::from(format!("{}.maps", path.display()))];
    let text = path.to_string_lossy();
    if let Some(base) = text.strip_suffix(".bin") {
        let alt = PathBuf::from(format!("{base}.maps"));
        if !out.contains(&alt) {
            out.push(alt);
        }
    }
    if let Some(parent) = path.parent() {
        let sibling = parent.join("maps.json");
        if !out.contains(&sibling) {
            out.push(sibling);
        }
    }
    out
}

/// Parse maps sidecar JSON text into a map registry (fd → info).
pub fn parse_maps_json(text: &str) -> Option<HashMap<u32, MapInfo>> {
    let entries = serde_json::from_str::<HashMap<String, MapInfo>>(text).ok()?;
    let mut maps = HashMap::new();
    for (fd, info) in entries {
        if let Ok(fd) = fd.parse::<u32>() {
            maps.insert(fd, info);
        }
    }
    Some(maps)
}

/// Serialize a map registry into deterministic compact sidecar JSON with
/// sorted fd keys (`{"1":{"map_type":"array",...}}`).
pub fn maps_to_sidecar_json(maps: &HashMap<u32, MapInfo>) -> String {
    let sorted: BTreeMap<String, MapInfo> = maps
        .iter()
        .map(|(fd, info)| (fd.to_string(), *info))
        .collect();
    serde_json::to_string(&sorted).unwrap_or_else(|_| "{}".to_string())
}

/// Load the first existing map sidecar for a program path, returning the
/// parsed registry and the raw JSON text. `None` when no sidecar exists;
/// an unparseable sidecar warns and returns `None` (matching the legacy
/// behaviour of `parse_maps_sidecar`).
pub fn load_maps_sidecar_text(path: &Path) -> Option<(HashMap<u32, MapInfo>, String)> {
    for sidecar in maps_sidecar_paths(path) {
        if !sidecar.is_file() {
            continue;
        }
        let Ok(text) = fs::read_to_string(&sidecar) else {
            continue;
        };
        match parse_maps_json(&text) {
            Some(maps) => return Some((maps, text)),
            None => {
                eprintln!(
                    "warning: ignoring unparseable maps sidecar {}",
                    sidecar.display()
                );
                return None;
            }
        }
    }
    None
}

/// Parse a map sidecar for `name` into a map registry (fd → info): the
/// explicit `<name>.maps`, the `<name-without-.bin>.maps` sibling, or a
/// `maps.json` next to the program (finding artifact directory, #204).
pub fn parse_maps_sidecar(name: &str) -> HashMap<u32, MapInfo> {
    load_maps_sidecar_text(Path::new(name))
        .map(|(maps, _)| maps)
        .unwrap_or_default()
}

/// Map metadata carried by `PtrToMap` and needed for key/value argument
/// validation and map-value access bounds (#89). Mirrors the kernel's
/// `struct bpf_map` attributes relevant to verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Deserialize, serde::Serialize)]
pub struct MapInfo {
    /// Kernel map type (only ARRAY is implemented so far).
    pub map_type: MapType,
    /// The key size in bytes.
    pub key_size: u32,
    /// The value size in bytes.
    pub value_size: u32,
    /// Maximum number of entries.
    pub max_entries: u32,
}

/// The subset of kernel `enum bpf_map_type` supported by the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum MapType {
    #[default]
    Array,
    /// A per-CPU ring buffer (kernel BPF_MAP_TYPE_RINGBUF, #101): the
    /// ringbuf reserve helpers take its pointer as R1.
    Ringbuf,
}

impl MapInfo {
    /// The default test map: ARRAY, 4-byte key, 8-byte value, one entry.
    pub fn array_default() -> Self {
        Self {
            map_type: MapType::Array,
            key_size: 4,
            value_size: 8,
            max_entries: 1,
        }
    }
}

/// A loaded BPF program: raw bytecode plus decoded instructions and
/// subprogram entry points.
#[derive(Default)]
pub(crate) struct BpfProg {
    name: String,
    location: String,
    raw_data: Vec<u8>,
    pub(crate) insns: Vec<BpfInsn>,
    subprogs: Vec<u32>,
    pub(crate) insn_cnt: u32,
    /// The first decode failure, if any: decode errors are program
    /// rejections (like the kernel's "unknown opcode"), so they are
    /// stored and reported by `verify()` as `Verdict::Unsafe` instead
    /// of aborting the load (issue #56).
    decode_error: Option<VerificationFailure>,
}

/// The verifier environment: owns the loaded program and runs the
/// full verification pipeline on it.
pub struct BpfVerifierEnv {
    pub(crate) prog: BpfProg, // BPF program data
    /// The concrete-side report of the last `verify()` call (v0.5).
    pub(crate) concrete_report: Option<ConcreteReport>,
    /// Map fd → metadata, resolved at load time for ldimm64 pseudo
    /// instructions (#89; kernel: check_ld_imm64 resolves the fd
    /// against the loader's table).
    pub(crate) maps: HashMap<u32, MapInfo>,
    /// The program type (#135): selects the context model for every
    /// axis (mini, spec, concrete) and the kernel load.
    prog_type: crate::prog_type::ProgType,
    /// The modeled kernel `nr_cpu_ids` (#203): bounds the
    /// `bpf_get_smp_processor_id` (helper 8) return to
    /// `[0, nr_cpu_ids - 1]` on every axis.
    nr_cpu_ids: u32,
}

impl Default for BpfVerifierEnv {
    fn default() -> Self {
        Self {
            prog: BpfProg::default(),
            concrete_report: None,
            maps: HashMap::new(),
            prog_type: crate::prog_type::ProgType::SocketFilter,
            nr_cpu_ids: DEFAULT_NR_CPU_IDS,
        }
    }
}

impl BpfVerifierEnv {
    pub fn new() -> Self {
        Self::default()
    }

    /// Load a BPF program from a binary file and return the instruction count.
    /// A sibling `<name>.maps` JSON sidecar ({"<fd>": {"map_type": "array",
    /// "key_size": 4, "value_size": 8, "max_entries": 1}}) registers the
    /// maps referenced by ldimm64 pseudo instructions (#89).
    pub fn setup_prog(&mut self, name: String) -> Result<u32> {
        self.load_maps_sidecar(&name);
        let raw_data =
            fs::read(&name).map_err(|e| anyhow::anyhow!("Failed to read '{}': {}", name, e))?;
        self.load_raw(raw_data, &name)
    }

    /// Register a map in the environment (kernel: the loader's fd table).
    pub fn register_map(&mut self, fd: u32, info: MapInfo) {
        self.maps.insert(fd, info);
    }

    /// Load map metadata from a `<name>.maps` JSON sidecar, if present.
    pub fn load_maps_sidecar(&mut self, name: &str) {
        for (fd, info) in parse_maps_sidecar(name) {
            self.register_map(fd, info);
        }
    }

    /// Load a BPF program from an in-memory byte buffer (the raw
    /// `struct bpf_insn` encoding) and return the instruction count.
    /// Identical semantics to [`Self::setup_prog`]: the same validation
    /// (multiple of 8, non-empty), the same decode behaviour (a decode
    /// error is stored and reported by `verify()` as `Verdict::Unsafe`),
    /// no filesystem involved. This is the entry point for the fuzzer
    /// (v0.7) to feed generated programs without a file round-trip.
    pub fn setup_prog_bytes(&mut self, bytes: &[u8]) -> Result<u32> {
        self.load_raw(bytes.to_vec(), "<memory>")
    }

    /// Shared loading logic: validate, decode, and fill `BpfProg` from
    /// raw bytecode. `label` is a display name only — the file path for
    /// `setup_prog`, `"<memory>"` for `setup_prog_bytes` (currently not
    /// used in any output).
    fn load_raw(&mut self, raw_data: Vec<u8>, label: &str) -> Result<u32> {
        if !raw_data.len().is_multiple_of(8) {
            anyhow::bail!(
                "Invalid BPF program: size {} is not a multiple of 8",
                raw_data.len()
            );
        }

        if raw_data.is_empty() {
            anyhow::bail!("BPF program is empty");
        }

        let insn_cnt = (raw_data.len() / 8) as u32;

        // decode every 8-byte instruction; the first decode error stops
        // the decode (like the kernel's per-instruction check loop).
        // ldimm64 (0x18) occupies two slots and is decoded as the
        // instruction plus a transparent marker entry (#89).
        let mut insns = Vec::with_capacity(insn_cnt as usize);
        let mut decode_error = None;
        match decode_program(&raw_data) {
            Ok(decoded) => insns = decoded,
            Err((idx, e)) => {
                decode_error = Some(VerificationFailure::new(idx as u32, e.to_string()));
            }
        }
        // resolve map fds from the registry at load time (kernel:
        // check_ld_imm64 resolves the fd against the loader's table)
        if decode_error.is_none() {
            for (i, insn) in insns.iter_mut().enumerate() {
                match insn {
                    BpfInsn::LdMapFd {
                        fd,
                        key_size,
                        value_size,
                        map_type,
                        ..
                    } => match self.maps.get(fd) {
                        Some(info) => {
                            *key_size = info.key_size;
                            *value_size = info.value_size;
                            *map_type = match info.map_type {
                                MapType::Array => 0,
                                MapType::Ringbuf => 1,
                            };
                        }
                        None => {
                            decode_error = Some(VerificationFailure::new(
                                i as u32,
                                format!("unknown map fd {}", fd),
                            ));
                            break;
                        }
                    },
                    BpfInsn::LdMapValue {
                        fd,
                        key_size,
                        value_size,
                        ..
                    } => match self.maps.get(fd) {
                        Some(info) => {
                            *key_size = info.key_size;
                            *value_size = info.value_size;
                        }
                        None => {
                            decode_error = Some(VerificationFailure::new(
                                i as u32,
                                format!("unknown map fd {}", fd),
                            ));
                            break;
                        }
                    },
                    _ => {}
                }
            }
            if decode_error.is_some() {
                insns.clear();
            }
        }

        self.prog.name = label.to_string();
        self.prog.location = label.to_string();
        self.prog.raw_data = raw_data;
        self.prog.insns = insns;
        self.prog.insn_cnt = insn_cnt;
        self.prog.decode_error = decode_error;

        Ok(insn_cnt)
    }

    /// Run the full verification pipeline: structural checks (nano),
    /// then path-sensitive exploration (mini — the most advanced pass,
    /// which includes the micro abstract execution). On accepted
    /// programs the concrete interpreter then runs and its reachable
    /// states are checked against the abstract states (Phase 2, #53);
    /// on rejected programs the concrete run is kept as an
    /// informational cross-check. A verification failure is not an
    /// error — it is returned as Ok(Verdict::Unsafe). The verdict is
    /// unchanged by the concrete side: an unsoundness is a model bug
    /// and is reported via [`BpfVerifierEnv::concrete_report_text`].
    /// The registered maps (fd → info) — used by the spec axis (#113).
    pub fn maps(&self) -> &HashMap<u32, MapInfo> {
        &self.maps
    }

    pub fn program_insns(&self) -> &[BpfInsn] {
        &self.prog.insns
    }

    /// The program type of the environment (#135).
    pub fn prog_type(&self) -> crate::prog_type::ProgType {
        self.prog_type
    }

    /// Set the program type (#135). Affects the context model of the
    /// next `verify()` and the kernel load.
    pub fn set_prog_type(&mut self, prog_type: crate::prog_type::ProgType) {
        self.prog_type = prog_type;
    }

    /// The modeled kernel `nr_cpu_ids` (#203).
    pub fn nr_cpu_ids(&self) -> u32 {
        self.nr_cpu_ids
    }

    /// Set the modeled kernel `nr_cpu_ids` (#203). Affects the helper 8
    /// return range on the next `verify()`, the spec axis and the
    /// runtime model of the same environment.
    pub fn set_nr_cpu_ids(&mut self, nr_cpu_ids: u32) {
        self.nr_cpu_ids = nr_cpu_ids.max(1);
    }

    pub fn verify(&mut self) -> Result<Verdict> {
        self.concrete_report = None;
        // a decode failure is a rejection: the program could not even be
        // decoded (unknown opcode, invalid register, reserved fields).
        // The concrete cross-check is skipped — there are no instructions
        // to run (issue #56).
        if let Some(failure) = &self.prog.decode_error {
            return Ok(Verdict::Unsafe(failure.clone()));
        }
        // structural checks (nano)
        let subprogs = match add_subprog(&self.prog.insns) {
            Ok(subprogs) => subprogs,
            Err(failure) => return self.reject_with_cross_check(failure, &[]),
        };
        self.prog.subprogs = subprogs;
        // the kernel's check_max_stack_depth: per-chain stack budgets
        // (combined stack size of N calls is M. Too large)
        if let Err(failure) = check_combined_stack_depth(&self.prog.insns, &self.prog.subprogs) {
            return self.reject_with_cross_check(failure, &[]);
        }
        let loop_heads = match check_cfg(&self.prog.insns, &self.prog.subprogs) {
            Ok(loop_heads) => loop_heads,
            Err(failure) => return self.reject_with_cross_check(failure, &[]),
        };
        // the kernel's check_unwind_insns placement rules (#169)
        if let Err(failure) = crate::cfg::check_unwind_placement(&self.prog.insns) {
            return self.reject_with_cross_check(failure, &loop_heads);
        }
        // path exploration (mini), collecting the per-pc abstract states
        let limits = VerifierLimits {
            prog_type: self.prog_type,
            nr_cpu_ids: self.nr_cpu_ids,
            ..VerifierLimits::default()
        };
        match verify_mini_with_states(&self.prog.insns, &loop_heads, &limits) {
            Err(failure) => self.reject_with_cross_check(failure, &loop_heads),
            Ok((_, abstract_states)) => {
                if let Err(failure) = check_combined_stack_depth_with_states(
                    &self.prog.insns,
                    &self.prog.subprogs,
                    &abstract_states,
                ) {
                    return self.reject_with_cross_check(failure, &loop_heads);
                }
                // ACCEPT: concrete run + coverage check — the Phase 2
                // soundness question (every concrete visited state must
                // be covered by an abstract state at the same pc)
                let mut report = ConcreteReport::default();
                let concrete_limits = ConcreteLimits {
                    prog_type: self.prog_type,
                    nr_cpu_ids: self.nr_cpu_ids,
                    ..ConcreteLimits::default()
                };
                match run_concrete_with_maps(
                    &self.prog.insns,
                    &loop_heads,
                    &concrete_limits,
                    &self.maps,
                ) {
                    Err(failure) => {
                        report.unexpected_failure = Some(failure);
                        report.verdict = ConcreteVerdict::Unsafe;
                    }
                    Ok(run) => {
                        report.inconclusive = run.inconclusive;
                        report.no_exit = run.no_exit;
                        report.violations = check_coverage(&abstract_states, &run);
                        report.verdict = if run.inconclusive {
                            ConcreteVerdict::Inconclusive
                        } else if !report.violations.is_empty() || run.no_exit {
                            // no_exit: mini accepted a program that never
                            // reaches exit concretely — a model bug
                            ConcreteVerdict::Unsafe
                        } else {
                            ConcreteVerdict::Safe
                        };
                    }
                }
                self.concrete_report = Some(report);
                Ok(Verdict::Safe)
            }
        }
    }

    /// Run the concrete interpreter on a rejected program for an
    /// informational cross-check: concrete also fails (expected),
    /// concrete executes the program the abstract rejected (precision
    /// candidate), or the concrete run is inconclusive (non-termination
    /// candidate). Loop heads are unknown when the structural pass
    /// failed; the state/step budgets still bound the run.
    fn reject_with_cross_check(
        &mut self,
        failure: crate::error::VerificationFailure,
        loop_heads: &[u32],
    ) -> Result<Verdict> {
        let mut report = ConcreteReport::default();
        let concrete_limits = ConcreteLimits {
            prog_type: self.prog_type,
            nr_cpu_ids: self.nr_cpu_ids,
            ..ConcreteLimits::default()
        };
        match run_concrete_with_maps(&self.prog.insns, loop_heads, &concrete_limits, &self.maps) {
            Err(concrete_failure) => {
                report.reject_note = Some(format!(
                    "concrete cross-check: also fails {}",
                    concrete_failure
                ));
                report.verdict = ConcreteVerdict::Unsafe;
            }
            Ok(run) if run.inconclusive => {
                // keep the structured flag in sync with the note
                report.inconclusive = true;
                report.reject_note = Some(
                    "concrete cross-check: inconclusive (non-terminating loop candidate)"
                        .to_string(),
                );
                report.verdict = ConcreteVerdict::Inconclusive;
            }
            Ok(run) if run.no_exit => {
                // every path converges into a deduplicated loop — the
                // program never reaches an exit
                report.no_exit = true;
                report.reject_note = Some(
                    "concrete cross-check: never reaches exit (non-terminating loop)".to_string(),
                );
                report.verdict = ConcreteVerdict::Unsafe;
            }
            Ok(_) => {
                report.reject_note = Some(
                    "concrete cross-check: the program executes concretely — precision candidate"
                        .to_string(),
                );
                report.verdict = ConcreteVerdict::Safe;
            }
        }
        self.concrete_report = Some(report);
        Ok(Verdict::Unsafe(failure))
    }

    /// The concrete-side report of the last verification: rendered text
    /// when the concrete side has anything noteworthy — coverage
    /// violations, an inconclusive run, an unexpected concrete failure,
    /// or a reject cross-check note. `None` only for a clean accept
    /// (no violations, conclusive run, no failures).
    pub fn concrete_report_text(&self) -> Option<String> {
        let report = self.concrete_report.as_ref()?;
        let mut out = String::new();
        if !report.violations.is_empty() {
            out.push_str(&format!(
                "concrete coverage: {} violation(s) — the abstract state does not cover the concrete run\n",
                report.violations.len()
            ));
            out.push_str(&render_coverage_report(
                &report.violations,
                &self.prog.insns,
            ));
        }
        if report.inconclusive {
            out.push_str(
                "concrete run inconclusive: exploration budget exceeded (non-terminating loop candidate)\n",
            );
        }
        if let Some(failure) = &report.unexpected_failure {
            out.push_str(&format!(
                "unexpected concrete failure (the abstract verifier accepted the program): {}\n",
                failure
            ));
        }
        if let Some(note) = &report.reject_note {
            out.push_str(&format!("{}\n", note));
        }
        if out.is_empty() { None } else { Some(out) }
    }
}

// ── Unit tests ────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::insn::*;
    use crate::testutil::*;

    #[test]
    fn setup_prog_reads_program() {
        let insns = [
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 42),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        let path = std::env::temp_dir().join(format!(
            "rand_verifier_setup_prog_{}.bpf",
            std::process::id()
        ));
        std::fs::write(&path, prog_bytes(&insns)).unwrap();

        let mut env = BpfVerifierEnv::new();
        let insn_cnt = env.setup_prog(path.to_str().unwrap().to_string()).unwrap();

        assert_eq!(insn_cnt, 2);
        assert_eq!(env.prog.insn_cnt, 2);
        assert_eq!(env.prog.insns.len(), 2);
        assert!(matches!(
            env.prog.insns[0],
            BpfInsn::MovImm { dst: 0, imm: 42 }
        ));
        assert!(matches!(env.prog.insns[1], BpfInsn::Exit));

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn setup_prog_bytes_basic() {
        let insns = [
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 42),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];

        let mut env = BpfVerifierEnv::new();
        let insn_cnt = env.setup_prog_bytes(&prog_bytes(&insns)).unwrap();

        assert_eq!(insn_cnt, 2);
        assert_eq!(env.prog.insn_cnt, 2);
        assert_eq!(env.prog.insns.len(), 2);
        assert!(matches!(
            env.prog.insns[0],
            BpfInsn::MovImm { dst: 0, imm: 42 }
        ));
        assert!(matches!(env.prog.insns[1], BpfInsn::Exit));
        assert_eq!(env.prog.name, "<memory>");
    }

    #[test]
    fn setup_prog_bytes_validation() {
        let mut env = BpfVerifierEnv::new();

        // empty input is rejected
        let err = env.setup_prog_bytes(&[]).unwrap_err();
        assert!(err.to_string().contains("BPF program is empty"));

        // a size that is not a multiple of 8 is rejected
        let err = env.setup_prog_bytes(&[0u8; 7]).unwrap_err();
        assert!(err.to_string().contains("not a multiple of 8"));
    }

    #[test]
    fn combined_stack_depth_counts_r10_alias_accesses() {
        let bytes = prog_bytes(&[
            insn_bytes(opcode::MOV_REG, 6, 10, 0, 0),
            insn_bytes(opcode::ADD_IMM, 6, 0, 0, -304),
            insn_bytes(0x7a, 6, 0, 0, 1),         // *(u64 *)(r6 + 0) = 1
            insn_bytes(opcode::CALL, 0, 1, 0, 2), // call subprogram at pc 6
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(0x7a, 10, 0, -240, 1), // *(u64 *)(r10 - 240) = 1
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ]);
        let mut env = BpfVerifierEnv::new();
        env.setup_prog_bytes(&bytes).unwrap();

        let verdict = env.verify().unwrap();
        assert!(
            matches!(verdict, Verdict::Unsafe(ref f) if f.message.contains("combined stack size")),
            "{verdict:?}"
        );
    }

    /// The byte-array loading path must behave identically to the file
    /// path for every corpus fixture: same verdict, same failure, same
    /// concrete report (both the rendered text and the structured
    /// fields).
    #[test]
    fn corpus_parity_bytes_vs_file() {
        for dir in ["tests/programs/accept", "tests/programs/reject"] {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                // skip docs and directories; corpus files have no extension
                if !path.is_file() || path.extension().is_some() {
                    continue;
                }
                let bytes = std::fs::read(&path).unwrap();

                // file path
                let mut env_file = BpfVerifierEnv::new();
                env_file
                    .setup_prog(path.to_str().unwrap().to_string())
                    .unwrap();
                let v_file = env_file.verify().unwrap();

                // byte array (maps sidecar registered the same way the
                // file path does, #89)
                let mut env_bytes = BpfVerifierEnv::new();
                env_bytes.load_maps_sidecar(path.to_str().unwrap());
                env_bytes.setup_prog_bytes(&bytes).unwrap();
                let v_bytes = env_bytes.verify().unwrap();

                // identical verdict and failure detail
                match (&v_file, &v_bytes) {
                    (Verdict::Safe, Verdict::Safe) => {}
                    (Verdict::Unsafe(a), Verdict::Unsafe(b)) => {
                        assert_eq!(a.insn_idx, b.insn_idx, "{:?}", path);
                        assert_eq!(a.message, b.message, "{:?}", path);
                    }
                    _ => panic!("verdict mismatch for {:?}", path),
                }

                // identical rendered concrete report
                assert_eq!(
                    env_file.concrete_report_text(),
                    env_bytes.concrete_report_text(),
                    "{:?}",
                    path
                );

                // identical structured report fields
                match (
                    env_file.concrete_report.as_ref(),
                    env_bytes.concrete_report.as_ref(),
                ) {
                    (None, None) => {}
                    (Some(a), Some(b)) => {
                        assert_eq!(a.inconclusive, b.inconclusive, "{:?}", path);
                        assert_eq!(a.reject_note, b.reject_note, "{:?}", path);
                        assert_eq!(
                            a.unexpected_failure.as_ref().map(|f| f.to_string()),
                            b.unexpected_failure.as_ref().map(|f| f.to_string()),
                            "{:?}",
                            path
                        );
                        assert_eq!(a.violations.len(), b.violations.len(), "{:?}", path);
                    }
                    _ => panic!("concrete report presence mismatch for {:?}", path),
                }
            }
        }
    }

    // ── test corpus (file fixtures) ─────────────────────────────────────────

    /// Load a corpus program file and run the full verification pipeline
    /// (nano structural checks + mini path exploration).
    fn verify_corpus_program(path: &std::path::Path) -> Verdict {
        let mut env = BpfVerifierEnv::new();
        env.setup_prog(path.to_str().unwrap().to_string()).unwrap();
        env.verify().unwrap()
    }

    /// Every program under tests/programs/accept/ must pass verification.

    #[test]
    fn corpus_accept_all() {
        let dir = std::path::Path::new("tests/programs/accept");
        let mut count = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            // skip docs and directories; corpus files have no extension
            if !path.is_file() || path.extension().is_some() {
                continue;
            }
            let verdict = verify_corpus_program(&path);
            assert!(
                matches!(verdict, Verdict::Safe),
                "accept program {:?} was rejected",
                path
            );
            count += 1;
        }
        assert!(count > 0, "no accept programs found in {:?}", dir);
    }

    /// Every program under tests/programs/reject/ must fail verification.

    #[test]
    fn dbg_st_imm_w() {
        let mut env = BpfVerifierEnv::new();
        env.setup_prog("tests/programs/accept/st_imm_w".to_string())
            .unwrap();
        match env.verify() {
            Ok(v) => eprintln!("verdict {:?}", v),
            Err(e) => eprintln!("verify error: {}", e),
        }
    }
    #[test]
    fn corpus_reject_all() {
        let dir = std::path::Path::new("tests/programs/reject");
        let mut count = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            // skip docs and directories; corpus files have no extension
            if !path.is_file() || path.extension().is_some() {
                continue;
            }
            match verify_corpus_program(&path) {
                Verdict::Safe => panic!("reject program {:?} was accepted", path),
                Verdict::Unsafe(failure) => {
                    println!("rejected as expected: {:?} → {}", path, failure);
                    count += 1;
                }
            }
        }
        assert!(count > 0, "no reject programs found in {:?}", dir);
    }

    /// Every accept program must also be concretely clean: the abstract
    /// states must cover every concrete reachable state (v0.5, #54).
    /// `corpus_accept_all` only checks the verdict — this test fixes the
    /// Phase 2 soundness claim for the whole accept corpus.

    #[test]
    fn corpus_accept_concrete_clean() {
        let dir = std::path::Path::new("tests/programs/accept");
        let mut count = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            // skip docs and directories; corpus files have no extension
            if !path.is_file() || path.extension().is_some() {
                continue;
            }
            let mut env = BpfVerifierEnv::new();
            env.setup_prog(path.to_str().unwrap().to_string()).unwrap();
            let verdict = env.verify().unwrap();
            assert!(
                matches!(verdict, Verdict::Safe),
                "accept program {:?} was rejected",
                path
            );
            let report = env.concrete_report.as_ref().expect("concrete report");
            assert!(
                report.violations.is_empty(),
                "accept program {:?} has coverage violations: {:?}",
                path,
                report.violations
            );
            assert!(
                !report.inconclusive,
                "accept program {:?} has an inconclusive concrete run",
                path
            );
            assert!(
                report.unexpected_failure.is_none(),
                "accept program {:?} has an unexpected concrete failure",
                path
            );
            count += 1;
        }
        assert!(count > 0, "no accept programs found in {:?}", dir);
    }

    /// Every reject program must produce a concrete cross-check note
    /// (the informational counterpart of the accept-side coverage check).

    #[test]
    fn corpus_reject_concrete_cross_check() {
        let dir = std::path::Path::new("tests/programs/reject");
        let mut count = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            // skip docs and directories; corpus files have no extension
            if !path.is_file() || path.extension().is_some() {
                continue;
            }
            let mut env = BpfVerifierEnv::new();
            env.setup_prog(path.to_str().unwrap().to_string()).unwrap();
            let verdict = env.verify().unwrap();
            assert!(
                matches!(verdict, Verdict::Unsafe(_)),
                "reject program {:?} was accepted",
                path
            );
            // decode-error rejects (e.g. ldimm64_bad_pseudo) have no
            // concrete run — nothing to cross-check
            let Some(report) = env.concrete_report.as_ref() else {
                continue;
            };
            let note = report
                .reject_note
                .as_deref()
                .expect("reject cross-check note");
            assert!(
                !note.is_empty(),
                "reject program {:?} has an empty note",
                path
            );
            assert!(
                report.unexpected_failure.is_none(),
                "reject program {:?} reported an unexpected concrete failure",
                path
            );
            count += 1;
        }
        assert!(count > 0, "no reject programs found in {:?}", dir);
    }

    // ── Concrete integration (v0.5, #53) ───────────────────────────────────

    /// Verify an in-memory program (raw bytes) and return the verdict
    /// plus the env (for the concrete report). No temp files involved
    /// since #64.
    fn verify_temp_program(insns: &[[u8; 8]]) -> (Verdict, BpfVerifierEnv) {
        let mut env = BpfVerifierEnv::new();
        env.setup_prog_bytes(&prog_bytes(insns)).unwrap();
        let verdict = env.verify().unwrap();
        (verdict, env)
    }

    #[test]
    fn verify_accept_runs_concrete_clean() {
        let insns = [
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 42),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        let (verdict, env) = verify_temp_program(&insns);
        assert!(matches!(verdict, Verdict::Safe));
        let report = env.concrete_report.as_ref().unwrap();
        assert!(report.violations.is_empty());
        assert!(!report.inconclusive);
        assert!(report.unexpected_failure.is_none());
        assert!(report.reject_note.is_none());
        // nothing noteworthy → no report text
        assert!(env.concrete_report_text().is_none());
    }

    #[test]
    fn verify_accept_prandom_program_clean() {
        // r0 = get_prandom_u32(-7); exit — helper seeds must all be
        // covered by the abstract unknown scalar range
        let insns = [
            insn_bytes(opcode::CALL, 0, 0, 0, 7),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        let (verdict, env) = verify_temp_program(&insns);
        assert!(matches!(verdict, Verdict::Safe));
        let report = env.concrete_report.as_ref().unwrap();
        assert!(report.violations.is_empty(), "{:?}", report.violations);
        assert!(!report.inconclusive);
        assert!(report.unexpected_failure.is_none());
    }

    #[test]
    fn helper_contracts_agree_across_mini_concrete_spec() {
        use crate::spec::{SpecVerdict, verify_spec_with};

        let check = |env: &mut BpfVerifierEnv, insns: &[[u8; 8]], label: &str| {
            env.setup_prog_bytes(&prog_bytes(insns)).unwrap();
            let verdict = env.verify().unwrap();
            assert!(
                matches!(verdict, Verdict::Safe),
                "{label}: mini rejected: {verdict:?}"
            );
            let report = env.concrete_report.as_ref().expect("concrete report");
            assert!(
                report.violations.is_empty(),
                "{label}: concrete violations {:?}",
                report.violations
            );
            assert!(!report.inconclusive, "{label}: concrete inconclusive");
            assert!(
                report.unexpected_failure.is_none(),
                "{label}: concrete failure {:?}",
                report.unexpected_failure
            );
            let spec = verify_spec_with(env.program_insns(), env.maps(), env.prog_type());
            assert_eq!(spec, SpecVerdict::Accept, "{label}: spec {spec:?}");
        };

        // No-argument scalar base helpers added in #171.
        for imm in [14, 15, 42, 80, 118] {
            let insns = [
                insn_bytes(opcode::CALL, 0, 0, 0, imm),
                insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            ];
            let mut env = BpfVerifierEnv::new();
            check(&mut env, &insns, &format!("helper {imm}"));
        }

        // get_current_ancestor_cgroup_id (123) takes a scalar argument.
        let ancestor = [
            insn_bytes(opcode::MOV_IMM, 1, 0, 0, 0),
            insn_bytes(opcode::CALL, 0, 0, 0, 123),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        let mut env = BpfVerifierEnv::new();
        check(&mut env, &ancestor, "helper 123");

        // map_delete_elem (3): map_add(map_fd,1); r2 = r10 - 8;
        // [r10-8] = 0; call 3; exit.
        let map_delete = [
            insn_bytes(opcode::LD_IMM64, 1, opcode::PSEUDO_MAP_FD, 0, 1),
            insn_bytes(0, 0, 0, 0, 0),
            insn_bytes(opcode::MOV_REG, 2, 10, 0, 0),
            insn_bytes(opcode::ADD_IMM, 2, 0, 0, -8),
            insn_bytes(opcode::MOV_IMM, 3, 0, 0, 0),
            insn_bytes(opcode::ST_STACK, 10, 3, -8, 0),
            insn_bytes(opcode::CALL, 0, 0, 0, 3),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        let mut env = BpfVerifierEnv::new();
        env.register_map(1, MapInfo::array_default());
        check(&mut env, &map_delete, "helper 3");
    }

    #[test]
    fn helper_return_model_rejects_map_update_branch_pruning() {
        // #222 reproducer 1: map_update_elem (helper 2) is RET_INTEGER in
        // the kernel (it can fail with -EINVAL/-ENOMEM), so R0 is an
        // unknown scalar and both sides of `if r0 != 0 goto +2` must be
        // explored. Modeling R0 as the constant 0 prunes the taken side
        // (which reaches "call 9999" — unknown func in the kernel).
        let insns = [
            insn_bytes(opcode::LD_IMM64, 1, opcode::PSEUDO_MAP_FD, 0, 1),
            insn_bytes(0, 0, 0, 0, 0),
            insn_bytes(opcode::MOV_REG, 2, 10, 0, 0),
            insn_bytes(opcode::ADD_IMM, 2, 0, 0, -4),
            insn_bytes(0x62, 10, 0, -4, 0), // *(u32 *)(r10 - 4) = 0
            insn_bytes(opcode::MOV_REG, 3, 10, 0, 0),
            insn_bytes(opcode::ADD_IMM, 3, 0, 0, -8),
            insn_bytes(0x7a, 10, 0, -8, 0), // *(u64 *)(r10 - 8) = 0
            insn_bytes(opcode::MOV_IMM, 4, 0, 0, 0),
            insn_bytes(opcode::CALL, 0, 0, 0, 2),
            insn_bytes(opcode::JNE_IMM, 0, 0, 2, 0), // if r0 != 0 goto +2
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(opcode::CALL, 0, 0, 0, 9999),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        let mut env = BpfVerifierEnv::new();
        env.register_map(1, MapInfo::array_default());
        env.setup_prog_bytes(&prog_bytes(&insns)).unwrap();
        match env.verify().unwrap() {
            Verdict::Unsafe(failure) => assert!(
                failure.message.contains("unknown helper"),
                "{}",
                failure.message
            ),
            other => panic!("mini must reject the pruned branch: {other:?}"),
        }
        // the spec does not model helper 9999, so its verdict on the exact
        // reproducer is Inconclusive (a non-finding) — it must not accept
        // the program either way
        let spec = crate::spec::verify_spec_with(env.program_insns(), env.maps(), env.prog_type());
        assert!(
            !matches!(spec, crate::spec::SpecVerdict::Accept),
            "spec accepted the pruned-branch program: {spec:?}"
        );

        // the same shape with a spec-visible violation on the taken side:
        // R2 is clobbered by the call, so `r0 = r2` reads an uninitialized
        // register (the kernel rejects both variants)
        let visible = [
            insn_bytes(opcode::LD_IMM64, 1, opcode::PSEUDO_MAP_FD, 0, 1),
            insn_bytes(0, 0, 0, 0, 0),
            insn_bytes(opcode::MOV_REG, 2, 10, 0, 0),
            insn_bytes(opcode::ADD_IMM, 2, 0, 0, -4),
            insn_bytes(0x62, 10, 0, -4, 0), // *(u32 *)(r10 - 4) = 0
            insn_bytes(opcode::MOV_REG, 3, 10, 0, 0),
            insn_bytes(opcode::ADD_IMM, 3, 0, 0, -8),
            insn_bytes(0x7a, 10, 0, -8, 0), // *(u64 *)(r10 - 8) = 0
            insn_bytes(opcode::MOV_IMM, 4, 0, 0, 0),
            insn_bytes(opcode::CALL, 0, 0, 0, 2),
            insn_bytes(opcode::JNE_IMM, 0, 0, 2, 0), // if r0 != 0 goto +2
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(opcode::MOV_REG, 0, 2, 0, 0), // r0 = r2 (uninit)
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        let mut env = BpfVerifierEnv::new();
        env.register_map(1, MapInfo::array_default());
        env.setup_prog_bytes(&prog_bytes(&visible)).unwrap();
        match env.verify().unwrap() {
            Verdict::Unsafe(failure) => assert!(
                failure.message.contains("uninitialized"),
                "{}",
                failure.message
            ),
            other => panic!("mini must reject the uninitialized read: {other:?}"),
        }
        assert!(matches!(
            crate::spec::verify_spec_with(env.program_insns(), env.maps(), env.prog_type()),
            crate::spec::SpecVerdict::Reject(_)
        ));
    }

    #[test]
    fn helper_return_model_rejects_r0_read_after_ringbuf_submit() {
        // #222 reproducer 2: ringbuf_submit (helper 132) is RET_VOID in the
        // kernel, so R0 is uninitialized after the call and the exit reads
        // an uninitialized R0 ("R0 !read_ok"). Modeling R0 as the constant
        // 0 accepts the program.
        let insns = [
            insn_bytes(opcode::LD_IMM64, 1, opcode::PSEUDO_MAP_FD, 0, 2),
            insn_bytes(0, 0, 0, 0, 0),
            insn_bytes(opcode::MOV_IMM, 2, 0, 0, 8),
            insn_bytes(opcode::MOV_IMM, 3, 0, 0, 0),
            insn_bytes(opcode::CALL, 0, 0, 0, 131),
            insn_bytes(opcode::JEQ_IMM, 0, 0, 3, 0), // if r0 == 0 goto exit
            insn_bytes(opcode::MOV_REG, 1, 0, 0, 0),
            insn_bytes(opcode::MOV_IMM, 2, 0, 0, 0),
            insn_bytes(opcode::CALL, 0, 0, 0, 132),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        let mut env = BpfVerifierEnv::new();
        env.register_map(
            2,
            MapInfo {
                map_type: MapType::Ringbuf,
                key_size: 0,
                value_size: 0,
                max_entries: 0,
            },
        );
        env.setup_prog_bytes(&prog_bytes(&insns)).unwrap();
        match env.verify().unwrap() {
            Verdict::Unsafe(failure) => assert!(
                failure.message.contains("R0") || failure.message.contains("uninitialized"),
                "{}",
                failure.message
            ),
            other => panic!("mini must reject the R0 read after RET_VOID: {other:?}"),
        }
        assert!(matches!(
            crate::spec::verify_spec_with(env.program_insns(), env.maps(), env.prog_type()),
            crate::spec::SpecVerdict::Reject(_)
        ));
    }

    #[test]
    fn smp_processor_id_campaign_shape_agrees_on_one_cpu() {
        // the campaign shape (#203, mut-2026122580-587): helper 8
        // result compared against 0, then dereferenced on the non-zero
        // path. With nr_cpu_ids = 1 the kernel proves r0 == 0 and
        // accepts; mini, concrete and spec must all agree.
        let insns = [
            insn_bytes(opcode::LD_IMM64, 1, opcode::PSEUDO_MAP_FD, 0, 1),
            insn_bytes(0, 0, 0, 0, 0),
            insn_bytes(opcode::MOV_REG, 2, 10, 0, 0),
            insn_bytes(opcode::ADD_IMM, 2, 0, 0, -8),
            insn_bytes(opcode::MOV_IMM, 3, 0, 0, 0),
            insn_bytes(opcode::ST_STACK, 10, 3, -8, 0),
            insn_bytes(opcode::CALL, 0, 0, 0, 8),
            insn_bytes(opcode::JEQ_IMM, 0, 0, 7, 0),
            insn_bytes(0x79, 4, 0, 0, 0), // r4 = *(u64 *)(r0 + 0)
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 1),
            insn_bytes(opcode::MOV_REG, 6, 1, 0, 0),
            insn_bytes(0x61, 2, 6, 0, 0), // r2 = *(u32 *)(r6 + 0)
            insn_bytes(opcode::JGT_IMM, 2, 0, 2, 16),
            insn_bytes(opcode::ST_STACK, 10, 2, -8, 0),
            insn_bytes(0x79, 0, 10, -8, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        let mut one = BpfVerifierEnv::new();
        one.register_map(1, MapInfo::array_default());
        one.set_nr_cpu_ids(1);
        one.setup_prog_bytes(&prog_bytes(&insns)).unwrap();
        assert!(matches!(one.verify().unwrap(), Verdict::Safe));
        let report = one.concrete_report.as_ref().expect("concrete report");
        assert!(report.violations.is_empty(), "{:?}", report.violations);
        assert!(report.unexpected_failure.is_none());
        assert_eq!(
            crate::spec::verify_spec_with_cpus(
                one.program_insns(),
                one.maps(),
                one.prog_type(),
                one.nr_cpu_ids()
            ),
            crate::spec::SpecVerdict::Accept
        );

        // with four CPUs the non-zero branch survives and every axis
        // rejects the scalar dereference at pc 8
        let mut four = BpfVerifierEnv::new();
        four.register_map(1, MapInfo::array_default());
        four.set_nr_cpu_ids(4);
        four.setup_prog_bytes(&prog_bytes(&insns)).unwrap();
        let verdict = four.verify().unwrap();
        assert!(
            matches!(verdict, Verdict::Unsafe(_)),
            "four CPUs must reject: {verdict:?}"
        );
        assert!(matches!(
            crate::spec::verify_spec_with_cpus(
                four.program_insns(),
                four.maps(),
                four.prog_type(),
                four.nr_cpu_ids()
            ),
            crate::spec::SpecVerdict::Reject(_)
        ));
    }

    #[test]
    fn verify_reject_uninit_cross_check() {
        // r0 = 1; r0 += r2 (uninitialized); exit
        let insns = [
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 1),
            insn_bytes(opcode::ADD_REG, 0, 2, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        let (verdict, env) = verify_temp_program(&insns);
        assert!(matches!(verdict, Verdict::Unsafe(_)));
        let report = env.concrete_report.as_ref().unwrap();
        let note = report.reject_note.as_deref().expect("reject note");
        assert!(note.contains("also fails"), "note: {}", note);
        assert!(env.concrete_report_text().is_some());
    }

    #[test]
    fn verify_reject_unreachable_precision_candidate() {
        // r0 = 1; jmp +1; r0 = 0; exit — insn 2 is unreachable (nano
        // reject), but the concrete interpreter executes the reachable
        // path fine → precision candidate
        let insns = [
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 1),
            insn_bytes(opcode::JMP, 0, 0, 1, 0),
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        let (verdict, env) = verify_temp_program(&insns);
        assert!(matches!(verdict, Verdict::Unsafe(_)));
        let report = env.concrete_report.as_ref().unwrap();
        let note = report.reject_note.as_deref().expect("reject note");
        assert!(note.contains("executes concretely"), "note: {}", note);
    }

    #[test]
    fn verify_reject_nonterminating_loop_inconclusive_note() {
        // r0 = 0; r0 += 1; jmp -2 — a never-converging loop: the
        // abstract rejects it, the concrete run is inconclusive
        let insns = [
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(opcode::ADD_IMM, 0, 0, 0, 1),
            insn_bytes(opcode::JMP, 0, 0, -2, 0),
        ];
        let (verdict, env) = verify_temp_program(&insns);
        assert!(matches!(verdict, Verdict::Unsafe(_)));
        let report = env.concrete_report.as_ref().unwrap();
        // the structured flag stays in sync with the note
        assert!(report.inconclusive);
        let note = report.reject_note.as_deref().expect("reject note");
        assert!(note.contains("inconclusive"), "note: {}", note);
    }

    #[test]
    fn verify_includes_mini() {
        // the pipeline runs the most advanced pass: a program that passes
        // the structural (nano) checks but exits with R0 unset is rejected
        // by the path exploration (mini)
        let insns = [insn_bytes(opcode::EXIT, 0, 0, 0, 0)];
        let path = std::env::temp_dir().join(format!(
            "rand_verifier_verify_mini_{}.bpf",
            std::process::id()
        ));
        std::fs::write(&path, prog_bytes(&insns)).unwrap();

        let mut env = BpfVerifierEnv::new();
        env.setup_prog(path.to_str().unwrap().to_string()).unwrap();
        match env.verify().unwrap() {
            Verdict::Safe => panic!("exit-only program was accepted by the full pipeline"),
            Verdict::Unsafe(failure) => {
                assert!(failure.message.contains("r0 is uninitialized at exit"));
            }
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn verify_decode_error_is_rejection() {
        // a program with an unknown opcode is rejected at decode time
        // (issue #56), with the failing instruction index; there are no
        // instructions, so no concrete cross-check runs
        let insns = [
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 1),
            insn_bytes(0xEF, 0, 0, 0, 0), // not in the kernel instruction table
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        let (verdict, env) = verify_temp_program(&insns);
        match verdict {
            Verdict::Safe => panic!("decode-error program was accepted"),
            Verdict::Unsafe(failure) => {
                assert_eq!(failure.insn_idx, 1);
                assert!(
                    failure.message.contains("unknown opcode"),
                    "{}",
                    failure.message
                );
            }
        }
        assert!(env.concrete_report.is_none());
    }

    // ── unwind_goto / unwind_exit cross-axis consistency (#169) ──────────────

    #[test]
    fn unwind_accept_fixtures_agree_across_axes() {
        for name in [
            "unwind_call_goto_exit",
            "unwind_goto_fallthrough",
            "unwind_exit_main",
            "unwind_callee_may_return_or_unwind",
        ] {
            let path = format!("tests/programs/accept/{name}");
            let mut env = BpfVerifierEnv::new();
            env.setup_prog(path).unwrap();
            let verdict = env.verify().unwrap();
            assert!(matches!(verdict, Verdict::Safe), "{name}: {verdict:?}");
            let report = env.concrete_report.as_ref().expect("concrete report");
            assert!(
                report.violations.is_empty(),
                "{name}: {:?}",
                report.violations
            );
            assert!(!report.inconclusive, "{name}");
            assert!(report.unexpected_failure.is_none(), "{name}");
            let spec =
                crate::spec::verify_spec_with(env.program_insns(), env.maps(), env.prog_type());
            assert!(
                matches!(spec, crate::spec::SpecVerdict::Accept),
                "{name}: spec {spec:?}"
            );
        }
    }

    #[test]
    fn unwind_reject_fixtures_agree_across_axes() {
        for name in [
            "unwind_goto_after_mov",
            "unwind_goto_jump_target",
            "unwind_goto_after_helper",
            "unwind_exit_main_uninit",
        ] {
            let path = format!("tests/programs/reject/{name}");
            let mut env = BpfVerifierEnv::new();
            env.setup_prog(path).unwrap();
            let verdict = env.verify().unwrap();
            assert!(matches!(verdict, Verdict::Unsafe(_)), "{name}: {verdict:?}");
            let report = env.concrete_report.as_ref().expect("concrete report");
            let note = report.reject_note.as_deref().expect("reject note");
            assert!(note.contains("also fails"), "{name}: {note}");
            let spec =
                crate::spec::verify_spec_with(env.program_insns(), env.maps(), env.prog_type());
            match spec {
                crate::spec::SpecVerdict::Reject(failure) => {
                    if name.contains("unwind_goto") {
                        assert!(
                            failure.message.contains("unwind_goto"),
                            "{name}: {}",
                            failure.message
                        );
                    } else {
                        assert!(
                            failure.message.contains("uninitialized"),
                            "{name}: {}",
                            failure.message
                        );
                    }
                }
                other => panic!("{name}: spec {other:?}"),
            }
        }
    }

    /// Cross-axis check for the direct helper API as well: both the
    /// placement path and the basic unwind flow reach every engine.
    #[test]
    fn unwind_insns_are_not_decode_unsupported_gaps() {
        // call sub @6; unwind_goto @4; r0=7; exit; r0=42; exit;
        // sub: r0=5; unwind_exit
        let insns = [
            insn_bytes(opcode::CALL, 0, 1, 0, 5),
            insn_bytes(opcode::JCOND, 0, opcode::UNWIND_GOTO, 2, 0),
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 7),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 42),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 5),
            insn_bytes(opcode::EXIT, 0, opcode::UNWIND_EXIT, 0, 0),
        ];
        let (verdict, env) = verify_temp_program(&insns);
        assert!(matches!(verdict, Verdict::Safe));
        let report = env.concrete_report.as_ref().unwrap();
        assert!(report.violations.is_empty());
        let spec = crate::spec::verify_spec_with(env.program_insns(), env.maps(), env.prog_type());
        assert_eq!(spec, crate::spec::SpecVerdict::Accept);
        assert!(
            !env.concrete_report_text()
                .unwrap_or_default()
                .contains("unsupported instruction")
        );
    }

    #[test]
    fn calls_shared_subprog_map_lookups_get_distinct_ids() {
        // calls__073 (calls: two calls that return map_value, #200):
        // main calls subprog1, which calls the shared subprog2 twice;
        // subprog2 does a map_lookup_elem and stores the nullable result
        // into the caller's stack slot passed as arg1. Main then
        // NULL-checks the two spilled results independently: the first
        // lookup non-null, the second NULL. Both lookup executions are at
        // the same pc, so a pc-derived id made the first NULL check refine
        // the second result's spill to non-null PTR_TO_MAP_VALUE — an
        // abstract under-approximation the concrete run caught at the
        // store (#199). With the per-execution id counter each lookup gets
        // its own id and the coverage check is clean.
        const ST_MEM_DW: u8 = 0x7a; // BPF_ST | BPF_MEM | BPF_DW
        const STX_MEM_DW: u8 = 0x7b; // BPF_STX | BPF_MEM | BPF_DW
        const PSEUDO_CALL: u8 = 1;
        let insns = [
            insn_bytes(opcode::MOV_REG, 1, 10, 0, 0),       // 0: r1 = fp
            insn_bytes(opcode::ADD_IMM, 1, 0, 0, -8),       // 1: r1 = fp-8
            insn_bytes(opcode::MOV_REG, 2, 10, 0, 0),       // 2: r2 = fp
            insn_bytes(opcode::ADD_IMM, 2, 0, 0, -16),      // 3: r2 = fp-16
            insn_bytes(opcode::CALL, 0, PSEUDO_CALL, 0, 8), // 4: call subprog1 (pc 13)
            insn_bytes(opcode::LD_STACK, 0, 10, -8, 0),     // 5: r0 = [fp-8]
            insn_bytes(opcode::JEQ_IMM, 0, 0, 1, 0),        // 6: if r0 == 0 goto 8
            insn_bytes(ST_MEM_DW, 0, 0, 0, 0),              // 7: *(u64 *)(r0) = 0
            insn_bytes(opcode::LD_STACK, 0, 10, -16, 0),    // 8: r0 = [fp-16]
            insn_bytes(opcode::JEQ_IMM, 0, 0, 1, 0),        // 9: if r0 == 0 goto 11
            insn_bytes(ST_MEM_DW, 0, 0, 0, 0),              // 10: *(u64 *)(r0) = 0
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),        // 11: r0 = 0
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),           // 12: exit
            insn_bytes(opcode::MOV_REG, 6, 1, 0, 0),        // 13: subprog1: r6 = r1
            insn_bytes(opcode::MOV_REG, 7, 2, 0, 0),        // 14: r7 = r2
            insn_bytes(opcode::CALL, 0, PSEUDO_CALL, 0, 3), // 15: call subprog2 (pc 19)
            insn_bytes(opcode::MOV_REG, 1, 7, 0, 0),        // 16: r1 = r7
            insn_bytes(opcode::CALL, 0, PSEUDO_CALL, 0, 1), // 17: call subprog2 (pc 19)
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),           // 18: return
            insn_bytes(opcode::MOV_REG, 6, 1, 0, 0),        // 19: subprog2: r6 = r1 (caller slot)
            insn_bytes(ST_MEM_DW, 10, 0, -8, 0),            // 20: [fp-8] = 0 (key)
            insn_bytes(opcode::MOV_REG, 2, 10, 0, 0),       // 21: r2 = fp
            insn_bytes(opcode::ADD_IMM, 2, 0, 0, -8),       // 22: r2 = fp-8
            insn_bytes(opcode::LD_IMM64, 1, opcode::PSEUDO_MAP_FD, 0, 1), // 23: r1 = map fd 1
            insn_bytes(0, 0, 0, 0, 0),                      // 24: ldimm64 second slot
            insn_bytes(opcode::CALL, 0, 0, 0, 1),           // 25: map_lookup_elem
            insn_bytes(STX_MEM_DW, 6, 0, 0, 0),             // 26: *r6 = r0
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),        // 27: r0 = 0
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),           // 28: return
        ];
        let mut env = BpfVerifierEnv::new();
        // fixup_map_hash_8b: HASH map with 8-byte key and 8-byte value
        env.register_map(
            1,
            MapInfo {
                map_type: MapType::Array,
                key_size: 8,
                value_size: 8,
                max_entries: 1,
            },
        );
        env.set_prog_type(crate::prog_type::ProgType::Xdp);
        env.setup_prog_bytes(&prog_bytes(&insns)).unwrap();
        let verdict = env.verify().unwrap();
        assert!(matches!(verdict, Verdict::Safe), "{verdict:?}");
        let report = env.concrete_report.as_ref().expect("concrete report");
        assert!(report.violations.is_empty(), "{:?}", report.violations);
        assert!(!report.inconclusive);
        assert!(report.unexpected_failure.is_none());

        // the two lookup executions at pc 25 have distinct ids, and the
        // first NULL check (pc 6) leaves the second lookup's spill slot
        // ([fp-16] = slot 1) nullable
        let limits = VerifierLimits {
            prog_type: crate::prog_type::ProgType::Xdp,
            ..VerifierLimits::default()
        };
        let (_, states) = verify_mini_with_states(env.program_insns(), &[], &limits).unwrap();
        let at_store = states.get(&7).expect("abstract state at the store pc");
        let state = at_store
            .iter()
            .find(|s| matches!(s.regs[0], crate::state::RegState::PtrToMapValue { .. }))
            .expect("a state with the non-null first lookup reaches the store");
        let crate::state::RegState::PtrToMapValue { id: first_id, .. } = state.regs[0] else {
            unreachable!()
        };
        let Some(crate::state::RegState::PtrToMapValueOrNull { id: second_id, .. }) =
            state.stack.spilled[1]
        else {
            panic!(
                "[fp-16] must stay nullable, got {:?}",
                state.stack.spilled[1]
            );
        };
        assert_ne!(first_id, second_id);
    }

    #[test]
    fn map_lookup_in_loop_gets_fresh_ids_and_converges() {
        // a bounded loop that executes map_lookup_elem each iteration and
        // spills the nullable result into [fp-16] (live at the loop head).
        // Each iteration allocates a new lookup id (#200); the state
        // equality must still prune the loop through the idmap (check_ids)
        // instead of rejecting it for non-convergence.
        const ST_MEM_DW: u8 = 0x7a; // BPF_ST | BPF_MEM | BPF_DW
        const STX_MEM_DW: u8 = 0x7b; // BPF_STX | BPF_MEM | BPF_DW
        let insns = [
            insn_bytes(opcode::LD_IMM64, 6, opcode::PSEUDO_MAP_FD, 0, 1), // 0: r6 = map fd 1
            insn_bytes(0, 0, 0, 0, 0),                                    // 1: ldimm64 second slot
            insn_bytes(opcode::MOV_IMM, 7, 0, 0, 0),                      // 2: r7 = 0 (i)
            insn_bytes(opcode::MOV_IMM, 8, 0, 0, 10),                     // 3: r8 = 10 (limit)
            insn_bytes(ST_MEM_DW, 10, 0, -8, 0),                          // 4: [fp-8] = 0 (key)
            insn_bytes(opcode::MOV_REG, 1, 6, 0, 0),                      // 5: loop head: r1 = r6
            insn_bytes(opcode::MOV_REG, 2, 10, 0, 0),                     // 6: r2 = fp
            insn_bytes(opcode::ADD_IMM, 2, 0, 0, -8),                     // 7: r2 = fp-8
            insn_bytes(opcode::CALL, 0, 0, 0, 1),                         // 8: map_lookup_elem
            insn_bytes(STX_MEM_DW, 10, 0, -16, 0),                        // 9: [fp-16] = r0
            insn_bytes(opcode::ADD_IMM, 7, 0, 0, 1),                      // 10: r7 += 1
            insn_bytes(opcode::JLT, 7, 8, -7, 0),                         // 11: if r7 < r8 goto 5
            insn_bytes(opcode::LD_STACK, 0, 10, -16, 0),                  // 12: r0 = [fp-16]
            insn_bytes(opcode::JEQ_IMM, 0, 0, 1, 0),                      // 13: if r0 == 0 goto 15
            insn_bytes(ST_MEM_DW, 0, 0, 0, 0),                            // 14: *(u64 *)(r0) = 0
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),                      // 15: r0 = 0
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),                         // 16: exit
        ];
        let mut env = BpfVerifierEnv::new();
        env.register_map(
            1,
            MapInfo {
                map_type: MapType::Array,
                key_size: 8,
                value_size: 8,
                max_entries: 1,
            },
        );
        env.set_prog_type(crate::prog_type::ProgType::Xdp);
        env.setup_prog_bytes(&prog_bytes(&insns)).unwrap();
        let limits = VerifierLimits {
            prog_type: crate::prog_type::ProgType::Xdp,
            ..VerifierLimits::default()
        };
        let (checkpoints, states) =
            verify_mini_with_states(env.program_insns(), &[5], &limits).unwrap();
        assert!(
            checkpoints < 20,
            "the loop must prune through the idmap, stored {checkpoints} checkpoints"
        );
        // the abstract side accepts and covers the concrete run
        let verdict = env.verify().unwrap();
        assert!(matches!(verdict, Verdict::Safe), "{verdict:?}");
        let report = env.concrete_report.as_ref().expect("concrete report");
        assert!(report.violations.is_empty(), "{:?}", report.violations);
        assert!(!report.inconclusive);
        assert!(report.unexpected_failure.is_none());
        // the spilled lookup result is tracked as a nullable map value
        // (pc 10 is the arrival after the spill at pc 9)
        assert!(
            states.get(&10).into_iter().flatten().any(|s| matches!(
                s.stack.spilled[1],
                Some(crate::state::RegState::PtrToMapValueOrNull { .. })
            )),
            "the loop body spills a nullable lookup result"
        );
    }

    // ── BPF_PSEUDO_FUNC / BPF_JMP32 JSET (#189) ──────────────────────────────

    #[test]
    fn pseudo_func_program_accepts_with_concrete_coverage() {
        // 0: r2 = func_ref +8 (target 9); 1: second slot;
        // 2: r3 = r2; 3: [r10-8] = r3; 4: r4 = [r10-8]; 5: r0 = 0;
        // 6: if r4 == r2 goto +1; 7: exit; 8: exit;
        // 9: r0 = 1; 10: exit
        let insns = [
            insn_bytes(opcode::LD_IMM64, 2, opcode::PSEUDO_FUNC, 0, 8),
            insn_bytes(0x00, 0, 0, 0, 0),
            insn_bytes(opcode::MOV_REG, 3, 2, 0, 0),
            insn_bytes(0x7b, 10, 3, -8, 0),
            insn_bytes(0x79, 4, 10, -8, 0),
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(opcode::JEQ, 4, 2, 1, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 1),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        let mut env = BpfVerifierEnv::new();
        env.setup_prog_bytes(&prog_bytes(&insns)).unwrap();
        let verdict = env.verify().unwrap();
        assert!(matches!(verdict, Verdict::Safe), "{verdict:?}");
        let report = env.concrete_report.as_ref().expect("concrete report");
        assert!(report.violations.is_empty(), "{:?}", report.violations);
        assert!(report.unexpected_failure.is_none());
    }

    #[test]
    fn pseudo_func_in_r0_at_exit_is_rejected() {
        // 0: r0 = func_ref +2 (target 3); 1: second slot; 2: exit;
        // 3: r0 = 1; 4: exit
        let insns = [
            insn_bytes(opcode::LD_IMM64, 0, opcode::PSEUDO_FUNC, 0, 2),
            insn_bytes(0x00, 0, 0, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 1),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        let mut env = BpfVerifierEnv::new();
        env.setup_prog_bytes(&prog_bytes(&insns)).unwrap();
        let verdict = env.verify().unwrap();
        assert!(
            matches!(verdict, Verdict::Unsafe(ref f) if f.message == "r0 is not a scalar value at exit"),
            "{verdict:?}"
        );
    }

    #[test]
    fn jmp32_jset_corpus_shape_accepts() {
        // the jmp32__002 shape: r7 = r8 = 0x8000_0000_0000_0000; the
        // 64-bit JSET is taken, the 32-bit JSET tests the low 32 bits
        // (both zero) and falls through to r0 = 2
        let insns = [
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(opcode::LD_IMM64, 7, 0, 0, 0),
            insn_bytes(0x00, 0, 0, 0, i32::MIN),
            insn_bytes(opcode::LD_IMM64, 8, 0, 0, 0),
            insn_bytes(0x00, 0, 0, 0, i32::MIN),
            insn_bytes(opcode::JSET, 7, 8, 1, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(opcode::JMP32_JSET, 7, 8, 1, 0),
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 2),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        let mut env = BpfVerifierEnv::new();
        env.setup_prog_bytes(&prog_bytes(&insns)).unwrap();
        let verdict = env.verify().unwrap();
        assert!(matches!(verdict, Verdict::Safe), "{verdict:?}");
        let report = env.concrete_report.as_ref().expect("concrete report");
        assert!(report.violations.is_empty(), "{:?}", report.violations);
        assert!(report.unexpected_failure.is_none());
    }

    // ── adversarial negation overflow (#223) ─────────────────────────────────

    #[test]
    fn verify_ldx_r10_i16_min_offset_rejects_without_overflow() {
        // #223 reproducer 1: `ldx r0, [r10-32768]; exit` — the LdMem
        // offset is i16::MIN; the stack-depth pass negates it and used to
        // overflow in debug builds (release wrapped to a bogus depth of 0)
        let insns = [
            insn_bytes(opcode::LD_STACK, 0, 10, i16::MIN, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        let (verdict, _env) = verify_temp_program(&insns);
        match verdict {
            Verdict::Safe => panic!("out-of-frame stack access was accepted"),
            Verdict::Unsafe(failure) => {
                assert_eq!(failure.insn_idx, 0);
                assert!(
                    failure.message.contains("exceeds the 512 byte frame"),
                    "{}",
                    failure.message
                );
            }
        }
    }

    #[test]
    fn verify_linked_scalar_sub_i64_min_constant_accepts_without_overflow() {
        // #223 reproducer 2: r6 = *(u32 *)(r1+0); r2 = r6;
        // r3 = 0x8000000000000000; r2 -= r3; r0 = 0; exit — the linked
        // scalar minus an i64::MIN constant negated the delta and used to
        // overflow in debug builds. The delta 2^63 is out of the s32
        // range, so the link is simply cleared and the program is valid.
        let insns = [
            insn_bytes(0x61, 6, 1, 0, 0),             // r6 = *(u32 *)(r1+0)
            insn_bytes(opcode::MOV_REG, 2, 6, 0, 0),  // r2 = r6
            insn_bytes(opcode::LD_IMM64, 3, 0, 0, 0), // r3 = 0x8000000000000000
            insn_bytes(0x00, 0, 0, 0, i32::MIN),
            insn_bytes(opcode::SUB_REG, 2, 3, 0, 0), // r2 -= r3
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0), // r0 = 0
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        let (verdict, env) = verify_temp_program(&insns);
        assert!(matches!(verdict, Verdict::Safe), "{verdict:?}");
        let report = env.concrete_report.as_ref().expect("concrete report");
        assert!(report.violations.is_empty(), "{:?}", report.violations);
        assert!(report.unexpected_failure.is_none());
    }

    // ── Worklist (v0.3) ──────────────────────────────────────────────────────
}
