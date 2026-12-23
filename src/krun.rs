// ── Kernel-side loading via the raw bpf() syscall (issues #59/#60) ──────────

use std::collections::{BTreeMap, HashMap};

use crate::env::{MapInfo, MapType};
use crate::klog::{ReasonCategory, categorize_reason, parse_verifier_log};

const BPF_MAP_CREATE: u32 = 0;
const BPF_MAP_LOOKUP_ELEM: u32 = 1;
const BPF_PROG_LOAD: u32 = 5;
/// `BPF_PROG_TEST_RUN` (linux/bpf.h enum bpf_cmd): execute an accepted
/// program with an explicit input and observe its return value, packet
/// and context outputs.
pub const BPF_PROG_TEST_RUN: u32 = 10;
const BPF_OBJ_GET_INFO_BY_FD: u32 = 15;
const BPF_PROG_TYPE_SOCKET_FILTER: u32 = 1;
const BPF_MAP_TYPE_ARRAY: u32 = 2;
const BPF_PSEUDO_MAP_FD: u8 = 1;
const BPF_PSEUDO_MAP_VALUE: u8 = 2;
/// 4 MiB verifier log buffer (#142): level-2 logs of pathological
/// programs overflow libbpf's 1 MiB default (errno=28 loses the verdict).
pub const LOG_BUF_SIZE: usize = 1 << 22;

/// `BPF_F_TEST_RND_HI32` (linux/bpf.h): randomize the high 32 bits
/// of registers the verifier proved only matter for their low half.
pub const BPF_F_TEST_RND_HI32: u32 = 1 << 2;
/// `BPF_F_TEST_STATE_FREQ` (linux/bpf.h): force frequent verifier
/// state pruning checkpoints (verifier internal test flag).
pub const BPF_F_TEST_STATE_FREQ: u32 = 1 << 3;
/// `BPF_F_TEST_REG_INVARIANTS` (linux/bpf.h): verify register
/// invariant tracking on every instruction (verifier internal test flag).
pub const BPF_F_TEST_REG_INVARIANTS: u32 = 1 << 7;

/// CAP_PERFMON (linux/capability.h): gates `allow_uninit_stack`,
/// `allow_ptr_leaks` and the speculative bypass (#143).
const CAP_PERFMON: u32 = 38;
/// `_LINUX_CAPABILITY_VERSION_3` (linux/capability.h).
const LINUX_CAPABILITY_VERSION_3: u32 = 0x2008_0522;
/// CAP_BPF (linux/capability.h): enough for BPF_PROG_LOAD —
/// `bpf_cap = bpf_token_capable(token, CAP_BPF)` passes the
/// `unprivileged_bpf_disabled` gate (kernel/bpf/syscall.c).
const CAP_BPF: u32 = 39;
/// CAP_NET_ADMIN: kept alongside CAP_BPF for net-namespace checks
/// (bpf_net_capable). It does not trigger any verifier leniency.
const CAP_NET_ADMIN: u32 = 12;

/// The outcome of loading a program into the real kernel verifier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KernelOutcome {
    /// The kernel verifier accepted the program.
    Accept,
    /// The kernel verifier rejected it; the reason is parsed from the
    /// verifier log.
    Reject {
        insn_idx: u32,
        message: String,
        category: ReasonCategory,
    },
    /// The load was not permitted (EPERM) — a privilege problem, not a
    /// verdict.
    Privilege,
    /// The kernel rejected the load with `errno` but the verifier log
    /// contained no error line (log truncated, or a non-verifier error).
    NoErrorLine { errno: i32 },
    /// The program could not even be prepared (empty, or not a multiple
    /// of 8 bytes).
    InvalidProgram,
}

const KNOWN_PROG_FLAGS: u32 =
    BPF_F_TEST_RND_HI32 | BPF_F_TEST_STATE_FREQ | BPF_F_TEST_REG_INVARIANTS;

/// The verifier test flags passed in `bpf_attr.prog_flags` (the subset
/// relevant to the kernel test flags in linux/bpf.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ProgFlags(u32);

impl ProgFlags {
    pub const NONE: Self = Self(0);
    pub const TEST_RND_HI32: Self = Self(BPF_F_TEST_RND_HI32);
    pub const TEST_STATE_FREQ: Self = Self(BPF_F_TEST_STATE_FREQ);
    pub const TEST_REG_INVARIANTS: Self = Self(BPF_F_TEST_REG_INVARIANTS);

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Parse `none`, comma/plus-separated flag names, or a numeric
    /// decimal/`0x` hex bitmask. Unknown names, empty components and
    /// bits outside the supported test flags are rejected.
    pub fn parse(value: &str) -> Option<Self> {
        let spec = value.trim();
        if spec.is_empty() {
            return None;
        }
        let mut bits = 0u32;
        for raw in spec.split([',', '+']) {
            let token = raw.trim();
            if token.is_empty() {
                return None;
            }
            let token_bits = match token {
                "none" => 0,
                "rnd-hi32" | "rnd_hi32" => BPF_F_TEST_RND_HI32,
                "state-freq" | "state_freq" => BPF_F_TEST_STATE_FREQ,
                "reg-invariants" | "reg_invariants" => BPF_F_TEST_REG_INVARIANTS,
                numeric => {
                    let parsed = match numeric
                        .strip_prefix("0x")
                        .or_else(|| numeric.strip_prefix("0X"))
                    {
                        Some(hex) => u32::from_str_radix(hex, 16).ok()?,
                        None => numeric.parse::<u32>().ok()?,
                    };
                    if parsed & !KNOWN_PROG_FLAGS != 0 {
                        return None;
                    }
                    parsed
                }
            };
            bits |= token_bits;
        }
        Some(Self(bits))
    }

    /// Canonical flag names, in bit order (empty for [`ProgFlags::NONE`]).
    pub fn names(self) -> Vec<&'static str> {
        let mut names = Vec::new();
        if self.0 & BPF_F_TEST_RND_HI32 != 0 {
            names.push("rnd-hi32");
        }
        if self.0 & BPF_F_TEST_STATE_FREQ != 0 {
            names.push("state-freq");
        }
        if self.0 & BPF_F_TEST_REG_INVARIANTS != 0 {
            names.push("reg-invariants");
        }
        names
    }
}

/// Loader options for [`load_with_kernel_maps_opts`]: verifier log
/// level (1 = errors only, 2 = full state dumps), ABI program type and
/// verifier test flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadOptions {
    pub log_level: u32,
    pub prog_type: u32,
    pub prog_flags: ProgFlags,
    /// `expected_attach_type` (offset 68 in `union bpf_attr`); `None`
    /// derives one from `prog_type` via [`default_expected_attach_type`].
    ///
    /// Program types that need it (`CGROUP_SKB`, `CGROUP_SOCK`,
    /// `CGROUP_SOCK_ADDR`, `CGROUP_SOCKOPT`, `SK_LOOKUP`, `SK_REUSEPORT`,
    /// `NETFILTER`) are rejected by `bpf_prog_load_check_attach()` with
    /// `-EINVAL` *before* the verifier runs, so the kernel emits no verifier
    /// log at all. Omitting the field therefore lost those verdicts
    /// entirely: they surfaced as `REJECT no-error-line errno=22` and were
    /// classified as infrastructure skips instead of a kernel REJECT.
    pub expected_attach_type: Option<u32>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            log_level: 1,
            prog_type: BPF_PROG_TYPE_SOCKET_FILTER,
            prog_flags: ProgFlags::NONE,
            expected_attach_type: None,
        }
    }
}

/// The BPF_PROG_LOAD attributes, in the kernel UAPI `union bpf_attr`
/// layout: only the fields of a plain load. The kernel zero-initializes
/// its own copy and reads `size` bytes (verified against
/// kernel/bpf/syscall.c), so the fields beyond this struct (BTF, line
/// info, ...) are zero = "not provided".
#[repr(C)]
#[derive(Default)]
struct BpfProgLoadAttr {
    prog_type: u32,
    insn_cnt: u32,
    insns: u64,
    license: u64,
    log_level: u32,
    log_size: u32,
    log_buf: u64,
    kern_version: u32,
    prog_flags: u32,
    prog_name: [u8; 16],
    prog_ifindex: u32,
    expected_attach_type: u32,
}

const _: () = assert!(std::mem::size_of::<BpfProgLoadAttr>() == 72);
const _: () = assert!(std::mem::offset_of!(BpfProgLoadAttr, kern_version) == 40);
const _: () = assert!(std::mem::offset_of!(BpfProgLoadAttr, prog_flags) == 44);
const _: () = assert!(std::mem::offset_of!(BpfProgLoadAttr, expected_attach_type) == 68);

/// Raw `bpf(BPF_MAP_CREATE, ...)` syscall (#89): creates a real map so
/// ldimm64 pseudo instructions can reference a live fd, like libbpf
/// does before the load. Returns the map fd, or the errno.
fn bpf_map_create(info: &MapInfo) -> Result<i32, i32> {
    let map_type = match info.map_type {
        MapType::Array => BPF_MAP_TYPE_ARRAY,
        MapType::Ringbuf => 27, // BPF_MAP_TYPE_RINGBUF
    };
    #[repr(C)]
    #[derive(Default)]
    struct BpfMapCreateAttr {
        map_type: u32,
        key_size: u32,
        value_size: u32,
        max_entries: u32,
        map_flags: u32,
        inner_map_fd: u32,
        numa_node: u32,
        map_name: [u8; 16],
        map_ifindex: u32,
        btf_fd: u32,
        btf_key_type_id: u32,
        btf_value_type_id: u32,
        btf_vmlinux_value_type_id: u32,
        map_extra: u64,
    }
    let attr = BpfMapCreateAttr {
        map_type,
        key_size: info.key_size,
        value_size: info.value_size,
        max_entries: info.max_entries,
        ..Default::default()
    };
    let rc = unsafe {
        libc::syscall(
            libc::SYS_bpf,
            BPF_MAP_CREATE,
            &attr as *const BpfMapCreateAttr,
            std::mem::size_of::<BpfMapCreateAttr>(),
        )
    };
    if rc < 0 {
        // libc::syscall reports every failure as -1 with the cause in
        // errno — return the real (positive) errno like bpf_prog_load
        // does, never the raw -1 (which aliases -EPERM and made every
        // map-create failure look like a privilege problem).
        Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(-1))
    } else {
        Ok(rc as i32)
    }
}

/// Replace the map-fd immediates of every ldimm64 pseudo instruction
/// with the real kernel fds (#89): for `BPF_PSEUDO_MAP_FD` the first
/// slot's imm is the fd; for `BPF_PSEUDO_MAP_VALUE` the second slot's
/// imm is the value offset and the first slot's imm is the fd. The
/// offset is preserved.
fn patch_map_fds(insns: &[u8], fds: &HashMap<u32, i32>) -> Vec<u8> {
    let mut out = insns.to_vec();
    let mut i = 0usize;
    while i + 16 <= out.len() {
        if out[i] == 0x18 {
            let pseudo = (out[i + 1] >> 4) & 0x0F;
            if pseudo == BPF_PSEUDO_MAP_FD || pseudo == BPF_PSEUDO_MAP_VALUE {
                let fd = u32::from_le_bytes([out[i + 4], out[i + 5], out[i + 6], out[i + 7]]);
                if let Some(real) = fds.get(&fd) {
                    out[i + 4..i + 8].copy_from_slice(&real.to_le_bytes());
                }
            }
            i += 16;
        } else {
            i += 8;
        }
    }
    out
}

/// Collect the map fds referenced by ldimm64 pseudo instructions.
pub fn referenced_map_fds(insns: &[u8]) -> Vec<u32> {
    let mut fds = Vec::new();
    let mut i = 0usize;
    while i + 16 <= insns.len() {
        if insns[i] == 0x18 {
            let pseudo = (insns[i + 1] >> 4) & 0x0F;
            if pseudo == BPF_PSEUDO_MAP_FD || pseudo == BPF_PSEUDO_MAP_VALUE {
                let fd =
                    u32::from_le_bytes([insns[i + 4], insns[i + 5], insns[i + 6], insns[i + 7]]);
                if !fds.contains(&fd) {
                    fds.push(fd);
                }
            }
            i += 16;
        } else {
            i += 8;
        }
    }
    fds
}

/// [`load_with_kernel`] with a map registry (#89): every referenced map
/// fd is created as a real kernel map (BPF_MAP_CREATE, ARRAY) and the
/// ldimm64 immediates are patched with the live fds before the load,
/// like libbpf does. The maps are closed afterwards.
pub fn load_with_kernel_maps(insns: &[u8], maps: &HashMap<u32, MapInfo>) -> KernelOutcome {
    load_with_kernel_maps_level(insns, maps, 1).0
}

/// [`load_with_kernel_maps`] with a log level (1 = errors only,
/// 2 = full state dumps kept on accept).
pub fn load_with_kernel_maps_level(
    insns: &[u8],
    maps: &HashMap<u32, MapInfo>,
    log_level: u32,
) -> (KernelOutcome, String) {
    load_with_kernel_maps_typed(insns, maps, log_level, BPF_PROG_TYPE_SOCKET_FILTER)
}

/// [`load_with_kernel_maps_level`] with an explicit `prog_type` ABI
/// number (#135): the context-access rules the verifier applies depend
/// on it.
pub fn load_with_kernel_maps_typed(
    insns: &[u8],
    maps: &HashMap<u32, MapInfo>,
    log_level: u32,
    prog_type: u32,
) -> (KernelOutcome, String) {
    load_with_kernel_maps_opts(
        insns,
        maps,
        LoadOptions {
            log_level,
            prog_type,
            prog_flags: ProgFlags::NONE,
            expected_attach_type: None,
        },
    )
}

/// [`load_with_kernel_maps_typed`] with explicit [`LoadOptions`]
/// (including `bpf_attr.prog_flags` verifier test flags).
pub fn load_with_kernel_maps_opts(
    insns: &[u8],
    maps: &HashMap<u32, MapInfo>,
    opts: LoadOptions,
) -> (KernelOutcome, String) {
    // create the referenced maps first
    let mut live: HashMap<u32, i32> = HashMap::new();
    for fd in referenced_map_fds(insns) {
        let Some(info) = maps.get(&fd) else {
            continue;
        };
        match bpf_map_create(info) {
            Ok(real) => {
                live.insert(fd, real);
            }
            Err(errno) => {
                // positive errno, the same convention as bpf_prog_load
                if errno == libc::EPERM {
                    return (KernelOutcome::Privilege, String::new());
                }
                return (KernelOutcome::NoErrorLine { errno }, String::new());
            }
        }
    }
    let patched = patch_map_fds(insns, &live);
    let (outcome, log) =
        load_with_level_typed_opts(&patched, opts.log_level, opts.prog_type, opts.prog_flags);
    for real in live.values() {
        unsafe { libc::close(*real) };
    }
    (outcome, log)
}

/// The `expected_attach_type` a program type needs to survive
/// `bpf_prog_load_check_attach()` (kernel/bpf/syscall.c:2777).
///
/// Six program types are rejected with `-EINVAL` from that check when
/// `expected_attach_type` is 0, before the verifier is ever reached, so the
/// kernel produces no verifier log. Picking the type's most permissive
/// attach type lets the kernel run the real verifier and report a genuine
/// verdict. Types not listed here accept any (or require zero) value.
pub fn default_expected_attach_type(prog_type: u32) -> u32 {
    // enum bpf_attach_type (include/uapi/linux/bpf.h)
    const BPF_CGROUP_INET_INGRESS: u32 = 0;
    const BPF_CGROUP_INET_SOCK_CREATE: u32 = 3;
    const BPF_CGROUP_INET4_BIND: u32 = 9;
    const BPF_CGROUP_SETSOCKOPT: u32 = 23;
    const BPF_SK_LOOKUP: u32 = 37;
    const BPF_SK_REUSEPORT_SELECT: u32 = 40;
    const BPF_NETFILTER: u32 = 46;

    // enum bpf_prog_type (include/uapi/linux/bpf.h)
    const BPF_PROG_TYPE_SK_LOOKUP_T: u32 = 30;
    match prog_type {
        8 => BPF_CGROUP_INET_INGRESS,     // CGROUP_SKB
        9 => BPF_CGROUP_INET_SOCK_CREATE, // CGROUP_SOCK
        18 => BPF_CGROUP_INET4_BIND,      // CGROUP_SOCK_ADDR
        25 => BPF_CGROUP_SETSOCKOPT,      // CGROUP_SOCKOPT
        BPF_PROG_TYPE_SK_LOOKUP_T => BPF_SK_LOOKUP,
        33 => BPF_SK_REUSEPORT_SELECT, // SK_REUSEPORT
        34 => BPF_NETFILTER,
        _ => 0,
    }
}

/// Raw `bpf(BPF_PROG_LOAD, ...)` syscall. `log_buf` receives the
/// verifier log. Returns the program fd, or the errno.
fn bpf_prog_load(
    insns: &[u8],
    log_buf: &mut [u8],
    log_level: u32,
    prog_type: u32,
    prog_flags: ProgFlags,
    expected_attach_type: Option<u32>,
) -> Result<i32, i32> {
    let mut attr = BpfProgLoadAttr {
        prog_type,
        insn_cnt: (insns.len() / 8) as u32,
        insns: insns.as_ptr() as u64,
        license: c"GPL".as_ptr() as u64,
        log_level,
        log_size: log_buf.len() as u32,
        log_buf: log_buf.as_mut_ptr() as u64,
        kern_version: 0,
        prog_flags: prog_flags.bits(),
        prog_name: [0; 16],
        prog_ifindex: 0,
        expected_attach_type: expected_attach_type
            .unwrap_or_else(|| default_expected_attach_type(prog_type)),
    };
    let ret = unsafe {
        libc::syscall(
            libc::SYS_bpf,
            BPF_PROG_LOAD as libc::c_int,
            &mut attr as *mut BpfProgLoadAttr as *mut libc::c_void,
            std::mem::size_of::<BpfProgLoadAttr>(),
        )
    };
    if ret < 0 {
        Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(-1))
    } else {
        Ok(ret as i32)
    }
}

/// The NUL-terminated verifier log from the buffer.
fn log_text(log_buf: &[u8]) -> String {
    let end = log_buf
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(log_buf.len());
    String::from_utf8_lossy(&log_buf[..end]).into_owned()
}

/// The capability axis of a kernel load (#143).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CapMode {
    /// Keep every capability (privileged load: allow_uninit_stack,
    /// allow_ptr_leaks, speculative bypass enabled).
    Priv,
    /// CAP_BPF + CAP_NET_ADMIN only — the old `--strict` behaviour
    /// (no CAP_PERFMON, so the privileged leniencies are off).
    CapBpf,
    /// CAP_BPF + CAP_NET_ADMIN + CAP_PERFMON: loads still work and
    /// CAP_PERFMON-gated rules are enabled while CAP_SYS_ADMIN is gone.
    CapBpfPerfmon,
    /// Drop every capability; requires a kernel built with
    /// `unprivileged_bpf_disabled=0` (see tools/kernel/unpriv.config).
    Unpriv,
}

impl CapMode {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "priv" | "privileged" => Some(CapMode::Priv),
            "cap-bpf" | "strict" => Some(CapMode::CapBpf),
            "cap-bpf-perfmon" => Some(CapMode::CapBpfPerfmon),
            "unpriv" | "unprivileged" => Some(CapMode::Unpriv),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            CapMode::Priv => "priv",
            CapMode::CapBpf => "cap-bpf",
            CapMode::CapBpfPerfmon => "cap-bpf-perfmon",
            CapMode::Unpriv => "unpriv",
        }
    }
}

/// Drop capabilities according to `mode` (see [`CapMode`]).
///
/// The privileged leniencies are gated by `bpf_token_capable(token,
/// CAP_PERFMON)` (`allow_uninit_stack`, `allow_ptr_leaks`, spec-bypass
/// — include/linux/bpf.h), and `bpf_ns_capable` treats **CAP_SYS_ADMIN
/// as a superset of every BPF capability** (kernel/bpf/token.c), so
/// dropping CAP_PERFMON alone is not enough — CAP_SYS_ADMIN must go
/// too. CAP_BPF is kept in the `cap-*` modes so `bpf_cap` still passes
/// the `unprivileged_bpf_disabled` gate and loads keep working.
///
/// Returns a diagnostic message, or an error when the capabilities
/// could not be dropped.
pub fn drop_caps(mode: CapMode) -> Result<String, String> {
    if mode == CapMode::Priv {
        return Ok("capabilities unchanged (privileged)".to_string());
    }
    drop_caps_inner(mode)
}

/// Drop every capability except the mode's mask so the kernel verifier
/// applies its strict rules (backwards-compatible alias for
/// [`CapMode::CapBpf`]).
///
/// The privileged leniencies are gated by `bpf_token_capable(token,
/// CAP_PERFMON)` (`allow_uninit_stack`, `allow_ptr_leaks`, spec-bypass
/// — include/linux/bpf.h), and `bpf_ns_capable` treats **CAP_SYS_ADMIN
/// as a superset of every BPF capability** (kernel/bpf/token.c), so
/// dropping CAP_PERFMON alone is not enough — CAP_SYS_ADMIN must go
/// too. CAP_BPF is kept so `bpf_cap` still passes the
/// `unprivileged_bpf_disabled` gate and loads keep working.
///
/// Returns a diagnostic message, or an error when the capabilities
/// could not be dropped.
pub fn drop_privileged_caps() -> Result<String, String> {
    drop_caps(CapMode::CapBpf)
}

fn drop_caps_inner(mode: CapMode) -> Result<String, String> {
    #[repr(C)]
    #[derive(Default)]
    struct CapHeader {
        version: u32,
        pid: i32,
    }
    #[repr(C)]
    #[derive(Default, Copy, Clone)]
    struct CapData {
        effective: u32,
        permitted: u32,
        inheritable: u32,
    }
    let mut hdr = CapHeader {
        version: LINUX_CAPABILITY_VERSION_3,
        pid: 0,
    };
    let mut data = [CapData::default(); 2]; // caps 0..31, 32..63
    let ret = unsafe {
        libc::syscall(
            libc::SYS_capget,
            &mut hdr as *mut CapHeader as *mut libc::c_void,
            data.as_mut_ptr() as *mut libc::c_void,
        )
    };
    if ret != 0 {
        return Err(format!(
            "capget failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    // capability words: caps 0..31 in data[0], 32..63 in data[1]
    let cap_net_admin_bit = 1u32 << CAP_NET_ADMIN;
    let cap_bpf_bit = 1u32 << (CAP_BPF % 32);
    let cap_perfmon_bit = 1u32 << (CAP_PERFMON % 32);
    let (keep0, keep1) = match mode {
        CapMode::Priv => unreachable!("handled above"),
        CapMode::CapBpf => (cap_net_admin_bit, cap_bpf_bit),
        CapMode::CapBpfPerfmon => (cap_net_admin_bit, cap_bpf_bit | cap_perfmon_bit),
        CapMode::Unpriv => (0, 0),
    };
    data[0].effective = keep0;
    data[0].permitted = keep0;
    data[0].inheritable = 0;
    data[1].effective = keep1;
    data[1].permitted = keep1;
    data[1].inheritable = 0;
    let ret = unsafe {
        libc::syscall(
            libc::SYS_capset,
            &hdr as *const CapHeader as *const libc::c_void,
            data.as_ptr() as *const libc::c_void,
        )
    };
    if ret != 0 {
        return Err(format!(
            "capset failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    // verify the drop took effect
    let mut after = [CapData::default(); 2];
    let ret = unsafe {
        libc::syscall(
            libc::SYS_capget,
            &mut hdr as *mut CapHeader as *mut libc::c_void,
            after.as_mut_ptr() as *mut libc::c_void,
        )
    };
    if ret != 0 || after[0].effective != keep0 || after[1].effective != keep1 {
        Err(format!(
            "capset did not take effect for mode {} (CAP_SYS_ADMIN/CAP_PERFMON still present?)",
            mode.name()
        ))
    } else {
        Ok(format!(
            "capability mode {} applied — privileged verifier rules disabled",
            mode.name()
        ))
    }
}

/// Load a raw eBPF program (kernel `struct bpf_insn` encoding) into the
/// kernel verifier and classify the outcome.
///
/// Loading is privileged on most systems
/// (`kernel.unprivileged_bpf_disabled = 2`): without root / CAP_BPF the
/// outcome is [`KernelOutcome::Privilege`].
pub fn load_with_kernel(insns: &[u8]) -> KernelOutcome {
    load_with_level(insns, 1).0
}

/// [`load_with_kernel`] plus the raw verifier log (diagnostics).
pub fn load_with_kernel_verbose(insns: &[u8]) -> (KernelOutcome, String) {
    load_with_level(insns, 1)
}

/// [`load_with_kernel_verbose`] at log_level 2 (BPF_LOG_LEVEL2): full
/// register/stack state dumps per instruction. Unlike level 1, the log
/// is kept even when the program is accepted — the kernel resets it on
/// success at level 1 (bpf_vlog_reset in do_check_common).
pub fn load_with_kernel_debug(insns: &[u8]) -> (KernelOutcome, String) {
    load_with_level(insns, 2)
}

fn load_with_level(insns: &[u8], log_level: u32) -> (KernelOutcome, String) {
    load_with_level_typed(insns, log_level, BPF_PROG_TYPE_SOCKET_FILTER)
}

/// [`load_with_level`] with an explicit program type (#135).
fn load_with_level_typed(insns: &[u8], log_level: u32, prog_type: u32) -> (KernelOutcome, String) {
    load_with_level_typed_opts(insns, log_level, prog_type, ProgFlags::NONE)
}

fn load_with_level_typed_opts(
    insns: &[u8],
    log_level: u32,
    prog_type: u32,
    prog_flags: ProgFlags,
) -> (KernelOutcome, String) {
    if insns.is_empty() || !insns.len().is_multiple_of(8) {
        return (KernelOutcome::InvalidProgram, String::new());
    }
    let mut log_buf = vec![0u8; LOG_BUF_SIZE];
    let outcome = match bpf_prog_load(insns, &mut log_buf, log_level, prog_type, prog_flags, None) {
        Ok(fd) => {
            // the fd is only a proof of acceptance — nothing to attach
            unsafe { libc::close(fd) };
            KernelOutcome::Accept
        }
        Err(errno) => {
            if errno == libc::EPERM {
                KernelOutcome::Privilege
            } else {
                let log = log_text(&log_buf);
                match parse_verifier_log(&log) {
                    Some((insn_idx, message)) => KernelOutcome::Reject {
                        insn_idx,
                        category: categorize_reason(&message),
                        message,
                    },
                    None => KernelOutcome::NoErrorLine { errno },
                }
            }
        }
    };
    (outcome, log_text(&log_buf))
}

// ── BPF_PROG_TEST_RUN differential transport ──────────────────────────

/// Input vector for one [`load_and_test_run`] execution: packet bytes,
/// context bytes and the kernel `repeat` count (default 1, matching
/// `bpf_prog_test_run_skb` which treats 0 as 1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestRunInput {
    pub data: Vec<u8>,
    pub ctx: Vec<u8>,
    pub repeat: u32,
}

impl Default for TestRunInput {
    fn default() -> Self {
        Self {
            data: Vec::new(),
            ctx: Vec::new(),
            repeat: 1,
        }
    }
}

/// Result of loading a program into the real kernel and running it via
/// `BPF_PROG_TEST_RUN`. `outcome` is the load verdict; when it is
/// [`KernelOutcome::Accept`] the observation fields are populated from
/// the test run (and are `None` when the test run itself failed, with
/// `test_run_errno` carrying the kernel errno).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelTestRun {
    pub outcome: KernelOutcome,
    pub log: String,
    pub retval: Option<u32>,
    pub data_out: Option<Vec<u8>>,
    pub ctx_out: Option<Vec<u8>>,
    pub duration: Option<u32>,
    /// ARRAY map entries read back after the run via
    /// `BPF_MAP_LOOKUP_ELEM`, keyed by (logical fd, entry index).
    pub map_values: BTreeMap<(u32, u64), Vec<u8>>,
    /// Errno of the `BPF_PROG_TEST_RUN` syscall itself, if it failed.
    pub test_run_errno: Option<i32>,
    /// First errno from reading an ARRAY map entry back, if any lookup
    /// failed (map comparison is then skipped by callers).
    pub map_lookup_error: Option<i32>,
}

impl KernelTestRun {
    fn empty(outcome: KernelOutcome, log: String) -> Self {
        Self {
            outcome,
            log,
            retval: None,
            data_out: None,
            ctx_out: None,
            duration: None,
            map_values: BTreeMap::new(),
            test_run_errno: None,
            map_lookup_error: None,
        }
    }
}

/// The `BPF_PROG_TEST_RUN` attributes, in the kernel UAPI `union
/// bpf_attr` layout (verified against include/uapi/linux/bpf.h).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BpfProgTestRunAttr {
    pub prog_fd: u32,
    pub retval: u32,
    pub data_size_in: u32,
    pub data_size_out: u32,
    pub data_in: u64,
    pub data_out: u64,
    pub repeat: u32,
    pub duration: u32,
    pub ctx_size_in: u32,
    pub ctx_size_out: u32,
    pub ctx_in: u64,
    pub ctx_out: u64,
    pub flags: u32,
    pub cpu: u32,
    pub batch_size: u32,
}

const _: () = assert!(std::mem::size_of::<BpfProgTestRunAttr>() == 80);
const _: () = assert!(std::mem::offset_of!(BpfProgTestRunAttr, prog_fd) == 0);
const _: () = assert!(std::mem::offset_of!(BpfProgTestRunAttr, retval) == 4);
const _: () = assert!(std::mem::offset_of!(BpfProgTestRunAttr, data_size_in) == 8);
const _: () = assert!(std::mem::offset_of!(BpfProgTestRunAttr, data_size_out) == 12);
const _: () = assert!(std::mem::offset_of!(BpfProgTestRunAttr, data_in) == 16);
const _: () = assert!(std::mem::offset_of!(BpfProgTestRunAttr, data_out) == 24);
const _: () = assert!(std::mem::offset_of!(BpfProgTestRunAttr, repeat) == 32);
const _: () = assert!(std::mem::offset_of!(BpfProgTestRunAttr, duration) == 36);
const _: () = assert!(std::mem::offset_of!(BpfProgTestRunAttr, ctx_size_in) == 40);
const _: () = assert!(std::mem::offset_of!(BpfProgTestRunAttr, ctx_size_out) == 44);
const _: () = assert!(std::mem::offset_of!(BpfProgTestRunAttr, ctx_in) == 48);
const _: () = assert!(std::mem::offset_of!(BpfProgTestRunAttr, ctx_out) == 56);
const _: () = assert!(std::mem::offset_of!(BpfProgTestRunAttr, flags) == 64);
const _: () = assert!(std::mem::offset_of!(BpfProgTestRunAttr, cpu) == 68);
const _: () = assert!(std::mem::offset_of!(BpfProgTestRunAttr, batch_size) == 72);
/// `offsetofend(union bpf_attr, test.batch_size)`: the kernel validates
/// unused bytes beyond this against zero (CHECK_ATTR), so passing the
/// exact 76-byte prefix avoids exposing struct tail padding.
const BPF_PROG_TEST_RUN_ATTR_SIZE: usize = 76;
const _: () = assert!(BPF_PROG_TEST_RUN_ATTR_SIZE == 76);

/// `BPF_MAP_LOOKUP_ELEM` attributes (UAPI `union bpf_attr` layout).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct BpfMapLookupElemAttr {
    map_fd: u32,
    key: u64,
    value: u64,
    flags: u64,
}
const _: () = assert!(std::mem::size_of::<BpfMapLookupElemAttr>() == 32);
const _: () = assert!(std::mem::offset_of!(BpfMapLookupElemAttr, key) == 8);
const _: () = assert!(std::mem::offset_of!(BpfMapLookupElemAttr, value) == 16);
const _: () = assert!(std::mem::offset_of!(BpfMapLookupElemAttr, flags) == 24);

/// `BPF_OBJ_GET_INFO_BY_FD` attributes (UAPI `union bpf_attr` layout).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct BpfObjGetInfoByFdAttr {
    bpf_fd: u32,
    info_len: u32,
    info: u64,
}
const _: () = assert!(std::mem::size_of::<BpfObjGetInfoByFdAttr>() == 16);

/// Prefix of `struct bpf_prog_info` through `xlated_prog_insns`; the
/// kernel copies back `min(info_len, sizeof(struct bpf_prog_info))`
/// bytes, so this prefix is enough to query and fetch the xlated image.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct BpfProgInfoPrefix {
    prog_type: u32,
    id: u32,
    tag: [u8; 8],
    jited_prog_len: u32,
    xlated_prog_len: u32,
    jited_prog_insns: u64,
    xlated_prog_insns: u64,
}
const _: () = assert!(std::mem::size_of::<BpfProgInfoPrefix>() == 40);
const _: () = assert!(std::mem::offset_of!(BpfProgInfoPrefix, xlated_prog_len) == 20);
const _: () = assert!(std::mem::offset_of!(BpfProgInfoPrefix, xlated_prog_insns) == 32);

/// Safety cap on entries read back per ARRAY map (sidecar metadata is
/// untrusted; normal maps in the corpus have 1 entry).
const MAX_MAP_LOOKUP_ENTRIES: u64 = 1024;

fn close_live_maps(live: &HashMap<u32, i32>) {
    for real in live.values() {
        unsafe { libc::close(*real) };
    }
}

fn bpf_prog_test_run(attr: &mut BpfProgTestRunAttr) -> Result<(), i32> {
    let ret = unsafe {
        libc::syscall(
            libc::SYS_bpf,
            BPF_PROG_TEST_RUN as libc::c_int,
            attr as *mut BpfProgTestRunAttr as *mut libc::c_void,
            BPF_PROG_TEST_RUN_ATTR_SIZE,
        )
    };
    if ret < 0 {
        Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(-1))
    } else {
        Ok(())
    }
}

fn bpf_map_lookup_elem(
    map_fd: i32,
    key_size: u32,
    value_size: u32,
    index: u64,
) -> Result<Vec<u8>, i32> {
    if key_size == 0 || value_size == 0 {
        return Err(-libc::EINVAL);
    }
    let mut key = vec![0u8; key_size as usize];
    let key_bytes = (index as u32).to_le_bytes();
    let n = key.len().min(key_bytes.len());
    key[..n].copy_from_slice(&key_bytes[..n]);
    let mut value = vec![0u8; value_size as usize];
    let mut attr = BpfMapLookupElemAttr {
        map_fd: map_fd as u32,
        key: key.as_ptr() as u64,
        value: value.as_mut_ptr() as u64,
        flags: 0,
    };
    let ret = unsafe {
        libc::syscall(
            libc::SYS_bpf,
            BPF_MAP_LOOKUP_ELEM as libc::c_int,
            &mut attr as *mut BpfMapLookupElemAttr as *mut libc::c_void,
            std::mem::size_of::<BpfMapLookupElemAttr>(),
        )
    };
    if ret < 0 {
        Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(-1))
    } else {
        Ok(value)
    }
}

fn bpf_obj_get_info_by_fd(attr: &mut BpfObjGetInfoByFdAttr) -> Result<(), i32> {
    let ret = unsafe {
        libc::syscall(
            libc::SYS_bpf,
            BPF_OBJ_GET_INFO_BY_FD as libc::c_int,
            attr as *mut BpfObjGetInfoByFdAttr as *mut libc::c_void,
            std::mem::size_of::<BpfObjGetInfoByFdAttr>(),
        )
    };
    if ret < 0 {
        Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(-1))
    } else {
        Ok(())
    }
}

/// Fetch the verifier-rewritten instruction image of an accepted program
/// via `BPF_OBJ_GET_INFO_BY_FD` (`bpf_prog_info.xlated_prog_insns`).
///
/// Requires CAP_BPF/CAP_PERFMON (or `bpf_dump_raw_ok`) for the kernel to
/// copy the image; returns `Err(-EPERM)` when the kernel zeroes the
/// pointer because the caller may not dump raw instructions. A program
/// with no xlated image yields `Ok(Vec::new())`.
pub fn fetch_xlated_prog_insns(prog_fd: i32) -> Result<Vec<u8>, i32> {
    let mut info = BpfProgInfoPrefix::default();
    let mut attr = BpfObjGetInfoByFdAttr {
        bpf_fd: prog_fd as u32,
        info_len: std::mem::size_of::<BpfProgInfoPrefix>() as u32,
        info: &mut info as *mut BpfProgInfoPrefix as u64,
    };
    bpf_obj_get_info_by_fd(&mut attr)?;
    let len = info.xlated_prog_len as usize;
    if len == 0 {
        return Ok(Vec::new());
    }
    let mut buf = vec![0u8; len];
    let mut info = BpfProgInfoPrefix {
        xlated_prog_len: len as u32,
        xlated_prog_insns: buf.as_mut_ptr() as u64,
        ..Default::default()
    };
    let mut attr = BpfObjGetInfoByFdAttr {
        bpf_fd: prog_fd as u32,
        info_len: std::mem::size_of::<BpfProgInfoPrefix>() as u32,
        info: &mut info as *mut BpfProgInfoPrefix as u64,
    };
    bpf_obj_get_info_by_fd(&mut attr)?;
    if info.xlated_prog_insns == 0 {
        return Err(-libc::EPERM);
    }
    let copied = (info.xlated_prog_len as usize).min(buf.len());
    buf.truncate(copied);
    Ok(buf)
}

type ArrayMapRead = (BTreeMap<(u32, u64), Vec<u8>>, Option<i32>);

fn read_array_map_values(live: &HashMap<u32, i32>, maps: &HashMap<u32, MapInfo>) -> ArrayMapRead {
    let mut values = BTreeMap::new();
    let mut error = None;
    let mut fds: Vec<u32> = live.keys().copied().collect();
    fds.sort_unstable();
    for fd in fds {
        let Some(info) = maps.get(&fd) else {
            continue;
        };
        if info.map_type != MapType::Array {
            continue;
        }
        let real = live[&fd];
        let entries = (info.max_entries as u64).min(MAX_MAP_LOOKUP_ENTRIES);
        for index in 0..entries {
            match bpf_map_lookup_elem(real, info.key_size, info.value_size, index) {
                Ok(value) => {
                    values.insert((fd, index), value);
                }
                Err(errno) => {
                    if error.is_none() {
                        error = Some(errno);
                    }
                    break;
                }
            }
        }
    }
    (values, error)
}

/// Load `insns` keeping the accepted program fd alive long enough to run
/// one `BPF_PROG_TEST_RUN`, then read every referenced ARRAY map entry
/// back via `BPF_MAP_LOOKUP_ELEM` and close all fds.
///
/// The map fd immediates are patched and the maps created exactly like
/// [`load_with_kernel_maps_opts`]. When the verifier log overflows at
/// level 2 (errno=28, no error line) the load is retried once at level
/// 1, mirroring the agent's retry, so a verdict is never lost. Map
/// contents start zeroed; a failed map lookup leaves `map_values`
/// partial and sets `map_lookup_error` so callers can skip comparison.
pub fn load_and_test_run(
    insns: &[u8],
    maps: &HashMap<u32, MapInfo>,
    opts: LoadOptions,
    input: TestRunInput,
) -> KernelTestRun {
    if insns.is_empty() || !insns.len().is_multiple_of(8) {
        return KernelTestRun::empty(KernelOutcome::InvalidProgram, String::new());
    }

    let mut live: HashMap<u32, i32> = HashMap::new();
    for fd in referenced_map_fds(insns) {
        let Some(info) = maps.get(&fd) else {
            continue;
        };
        match bpf_map_create(info) {
            Ok(real) => {
                live.insert(fd, real);
            }
            Err(errno) => {
                close_live_maps(&live);
                let outcome = if errno == libc::EPERM {
                    KernelOutcome::Privilege
                } else {
                    KernelOutcome::NoErrorLine { errno }
                };
                return KernelTestRun::empty(outcome, String::new());
            }
        }
    }
    let patched = patch_map_fds(insns, &live);

    let mut log_buf = vec![0u8; LOG_BUF_SIZE];
    let mut loaded = bpf_prog_load(
        &patched,
        &mut log_buf,
        opts.log_level,
        opts.prog_type,
        opts.prog_flags,
        opts.expected_attach_type,
    );
    let mut log = log_text(&log_buf);
    if let Err(errno) = loaded
        && opts.log_level > 1
        && errno == 28
        && parse_verifier_log(&log).is_none()
    {
        let mut retry_buf = vec![0u8; LOG_BUF_SIZE];
        loaded = bpf_prog_load(
            &patched,
            &mut retry_buf,
            1,
            opts.prog_type,
            opts.prog_flags,
            opts.expected_attach_type,
        );
        log = log_text(&retry_buf);
    }

    let prog_fd = match loaded {
        Ok(fd) => fd,
        Err(errno) => {
            let outcome = if errno == libc::EPERM {
                KernelOutcome::Privilege
            } else {
                match parse_verifier_log(&log) {
                    Some((insn_idx, message)) => KernelOutcome::Reject {
                        insn_idx,
                        category: categorize_reason(&message),
                        message,
                    },
                    None => KernelOutcome::NoErrorLine { errno },
                }
            };
            close_live_maps(&live);
            return KernelTestRun::empty(outcome, log);
        }
    };

    // data_out is sized generously so normal packet growth does not hit
    // ENOSPC; the kernel reports the actual byte count in data_size_out.
    let data_size_in = input.data.len() as u32;
    let mut data_in = input.data;
    let mut data_out = vec![0u8; data_in.len().max(4096)];
    let mut ctx_in = input.ctx;
    let mut ctx_out = vec![0u8; 192];
    let mut attr = BpfProgTestRunAttr {
        prog_fd: prog_fd as u32,
        retval: 0,
        data_size_in,
        data_size_out: data_out.len() as u32,
        data_in: if data_in.is_empty() {
            0
        } else {
            data_in.as_mut_ptr() as u64
        },
        data_out: data_out.as_mut_ptr() as u64,
        repeat: input.repeat,
        duration: 0,
        ctx_size_in: ctx_in.len() as u32,
        ctx_size_out: ctx_out.len() as u32,
        ctx_in: if ctx_in.is_empty() {
            0
        } else {
            ctx_in.as_mut_ptr() as u64
        },
        ctx_out: ctx_out.as_mut_ptr() as u64,
        flags: 0,
        cpu: 0,
        batch_size: 0,
    };

    let mut result = KernelTestRun::empty(KernelOutcome::Accept, log);
    match bpf_prog_test_run(&mut attr) {
        Ok(()) => {
            let data_len = (attr.data_size_out as usize).min(data_out.len());
            data_out.truncate(data_len);
            let ctx_len = (attr.ctx_size_out as usize).min(ctx_out.len());
            ctx_out.truncate(ctx_len);
            let (map_values, map_lookup_error) = read_array_map_values(&live, maps);
            result.retval = Some(attr.retval);
            result.data_out = Some(data_out);
            result.ctx_out = Some(ctx_out);
            result.duration = Some(attr.duration);
            result.map_values = map_values;
            result.map_lookup_error = map_lookup_error;
        }
        Err(errno) => {
            result.test_run_errno = Some(errno);
        }
    }

    unsafe { libc::close(prog_fd) };
    close_live_maps(&live);
    result
}

// ── Unit tests ────────────────────────────────────────────────────────

#[cfg(test)]
mod prog_flags_tests {
    use super::*;

    #[test]
    fn kernel_flag_constants_match_uapi() {
        assert_eq!(BPF_F_TEST_RND_HI32, 1 << 2);
        assert_eq!(BPF_F_TEST_STATE_FREQ, 1 << 3);
        assert_eq!(BPF_F_TEST_REG_INVARIANTS, 1 << 7);
        assert_eq!(ProgFlags::NONE.bits(), 0);
        assert_eq!(ProgFlags::TEST_RND_HI32.bits(), 4);
        assert_eq!(ProgFlags::TEST_STATE_FREQ.bits(), 8);
        assert_eq!(ProgFlags::TEST_REG_INVARIANTS.bits(), 128);
    }

    #[test]
    fn prog_flags_parse_names_aliases_and_numeric() {
        assert_eq!(ProgFlags::parse("none"), Some(ProgFlags::NONE));
        assert_eq!(ProgFlags::parse("rnd-hi32"), Some(ProgFlags::TEST_RND_HI32));
        assert_eq!(
            ProgFlags::parse("state-freq"),
            Some(ProgFlags::TEST_STATE_FREQ)
        );
        assert_eq!(
            ProgFlags::parse("reg-invariants"),
            Some(ProgFlags::TEST_REG_INVARIANTS)
        );
        assert_eq!(ProgFlags::parse("rnd_hi32"), Some(ProgFlags::TEST_RND_HI32));
        assert_eq!(
            ProgFlags::parse("state_freq"),
            Some(ProgFlags::TEST_STATE_FREQ)
        );
        assert_eq!(
            ProgFlags::parse("reg_invariants"),
            Some(ProgFlags::TEST_REG_INVARIANTS)
        );
        assert_eq!(
            ProgFlags::parse("rnd-hi32,state-freq"),
            Some(ProgFlags::TEST_RND_HI32.union(ProgFlags::TEST_STATE_FREQ))
        );
        assert_eq!(
            ProgFlags::parse("rnd_hi32+reg_invariants"),
            Some(ProgFlags::TEST_RND_HI32.union(ProgFlags::TEST_REG_INVARIANTS))
        );
        assert_eq!(ProgFlags::parse("0"), Some(ProgFlags::NONE));
        assert_eq!(ProgFlags::parse("0x0"), Some(ProgFlags::NONE));
        assert_eq!(
            ProgFlags::parse("12"),
            Some(ProgFlags::TEST_RND_HI32.union(ProgFlags::TEST_STATE_FREQ))
        );
        assert_eq!(
            ProgFlags::parse("0x8c"),
            Some(
                ProgFlags::TEST_RND_HI32
                    .union(ProgFlags::TEST_STATE_FREQ)
                    .union(ProgFlags::TEST_REG_INVARIANTS)
            )
        );
    }

    #[test]
    fn prog_flags_parse_rejects_invalid() {
        assert_eq!(ProgFlags::parse(""), None);
        assert_eq!(ProgFlags::parse("   "), None);
        assert_eq!(ProgFlags::parse("bogus"), None);
        assert_eq!(ProgFlags::parse("rnd-hi32,"), None);
        assert_eq!(ProgFlags::parse(",rnd-hi32"), None);
        assert_eq!(ProgFlags::parse("rnd-hi32++state-freq"), None);
        assert_eq!(ProgFlags::parse("rnd-hi32 bogus"), None);
        assert_eq!(ProgFlags::parse("0x1"), None);
        assert_eq!(ProgFlags::parse("256"), None);
        assert_eq!(ProgFlags::parse("0x10"), None);
        assert_eq!(ProgFlags::parse("0x"), None);
    }

    #[test]
    fn prog_flags_names_union_and_bits() {
        assert!(ProgFlags::NONE.names().is_empty());
        assert_eq!(ProgFlags::TEST_RND_HI32.names(), vec!["rnd-hi32"]);
        let all = ProgFlags::TEST_RND_HI32
            .union(ProgFlags::TEST_STATE_FREQ)
            .union(ProgFlags::TEST_REG_INVARIANTS);
        assert_eq!(all.bits(), 4 | 8 | 128);
        assert_eq!(
            all.names(),
            vec!["rnd-hi32", "state-freq", "reg-invariants"]
        );
        assert_eq!(
            ProgFlags::parse("rnd-hi32,state-freq,reg-invariants"),
            Some(all)
        );
        let mut rebuilt = ProgFlags::NONE;
        for name in all.names() {
            rebuilt = rebuilt.union(ProgFlags::parse(name).expect("canonical name parses"));
        }
        assert_eq!(rebuilt, all);
    }

    #[test]
    fn load_options_default_is_socket_filter_level1_no_flags() {
        let opts = LoadOptions::default();
        assert_eq!(opts.log_level, 1);
        assert_eq!(opts.prog_type, 1);
        assert_eq!(opts.prog_flags, ProgFlags::NONE);
    }

    #[test]
    fn bpf_prog_load_attr_layout_matches_uapi() {
        assert_eq!(std::mem::size_of::<BpfProgLoadAttr>(), 72);
        assert_eq!(std::mem::offset_of!(BpfProgLoadAttr, kern_version), 40);
        assert_eq!(std::mem::offset_of!(BpfProgLoadAttr, prog_flags), 44);
        assert_eq!(
            std::mem::offset_of!(BpfProgLoadAttr, expected_attach_type),
            68,
            "expected_attach_type sits at byte 68 of union bpf_attr"
        );
        let attr = BpfProgLoadAttr::default();
        assert_eq!(attr.kern_version, 0);
        assert_eq!(attr.prog_flags, 0);
    }
}

#[cfg(test)]
mod cap_mode_tests {
    use super::*;

    #[test]
    fn cap_mode_names_and_aliases() {
        assert_eq!(CapMode::parse("strict"), Some(CapMode::CapBpf));
        assert_eq!(CapMode::parse("cap-bpf"), Some(CapMode::CapBpf));
        assert_eq!(CapMode::parse("unpriv"), Some(CapMode::Unpriv));
        assert_eq!(
            CapMode::parse("cap-bpf-perfmon"),
            Some(CapMode::CapBpfPerfmon)
        );
        assert_eq!(CapMode::parse("priv"), Some(CapMode::Priv));
        assert_eq!(CapMode::parse("nope"), None);
        assert_eq!(CapMode::CapBpf.name(), "cap-bpf");
        assert_eq!(CapMode::Unpriv.name(), "unpriv");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // real-encoding programs: r0 = 0; exit
    const MINIMAL_EXIT: [u8; 16] = [
        0xb7, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // r0 = 0
        0x95, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // exit
    ];

    // call unknown#99; exit — every kernel rejects this
    const UNKNOWN_HELPER: [u8; 16] = [
        0x85, 0x00, 0x00, 0x00, 0x63, 0x00, 0x00, 0x00, // call 99
        0x95, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // exit
    ];

    /// Smoke tests against the real kernel: skipped (not failed) when
    /// the bpf() syscall is not permitted — on privileged hosts (CI
    /// root runner, sudo) they assert the kernel behavior itself.
    #[test]
    fn kernel_load_accept_smoke() {
        match load_with_kernel(&MINIMAL_EXIT) {
            KernelOutcome::Privilege => {
                eprintln!("skipped: the bpf() syscall is not permitted here")
            }
            KernelOutcome::Accept => {}
            other => panic!("expected accept, got {:?}", other),
        }
    }

    #[test]
    fn kernel_load_reject_smoke() {
        match load_with_kernel(&UNKNOWN_HELPER) {
            KernelOutcome::Privilege => {
                eprintln!("skipped: the bpf() syscall is not permitted here")
            }
            KernelOutcome::Reject {
                insn_idx, category, ..
            } => {
                assert_eq!(insn_idx, 0);
                assert_eq!(category, ReasonCategory::HelperArgs);
            }
            other => panic!("expected reject, got {:?}", other),
        }
    }

    #[test]
    fn kernel_load_invalid_program() {
        assert_eq!(load_with_kernel(&[]), KernelOutcome::InvalidProgram);
        assert_eq!(load_with_kernel(&[0u8, 1u8]), KernelOutcome::InvalidProgram);
    }

    /// Regression test for the map-create errno path: libc::syscall
    /// reports every failure as -1 with the cause in errno, so
    /// returning the raw return value as the errno made every
    /// map-create failure look like `-EPERM` (also -1) and misreported
    /// the real cause as a privilege problem. On privileged hosts the
    /// create succeeds (fd > 0); on unprivileged hosts it fails with
    /// the real, positive errno (EPERM).
    #[test]
    fn map_create_errno_is_positive() {
        match bpf_map_create(&MapInfo::array_default()) {
            Ok(fd) => {
                assert!(fd > 0, "map fd must be positive, got {fd}");
                unsafe { libc::close(fd) };
            }
            Err(errno) => {
                assert!(
                    errno > 0,
                    "map-create failure must report the real positive errno, got {errno}"
                );
            }
        }
    }
}

#[cfg(test)]
mod test_run_tests {
    use super::*;

    // r0 = 0; exit
    const MINIMAL_EXIT: [u8; 16] = [
        0xb7, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x95, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ];

    #[test]
    fn test_run_command_constants_match_uapi() {
        assert_eq!(BPF_PROG_TEST_RUN, 10);
        assert_eq!(BPF_MAP_LOOKUP_ELEM, 1);
        assert_eq!(BPF_OBJ_GET_INFO_BY_FD, 15);
    }

    #[test]
    fn test_run_attr_layout_matches_uapi() {
        assert_eq!(std::mem::size_of::<BpfProgTestRunAttr>(), 80);
        assert_eq!(std::mem::offset_of!(BpfProgTestRunAttr, prog_fd), 0);
        assert_eq!(std::mem::offset_of!(BpfProgTestRunAttr, retval), 4);
        assert_eq!(std::mem::offset_of!(BpfProgTestRunAttr, data_size_in), 8);
        assert_eq!(std::mem::offset_of!(BpfProgTestRunAttr, data_size_out), 12);
        assert_eq!(std::mem::offset_of!(BpfProgTestRunAttr, data_in), 16);
        assert_eq!(std::mem::offset_of!(BpfProgTestRunAttr, data_out), 24);
        assert_eq!(std::mem::offset_of!(BpfProgTestRunAttr, repeat), 32);
        assert_eq!(std::mem::offset_of!(BpfProgTestRunAttr, duration), 36);
        assert_eq!(std::mem::offset_of!(BpfProgTestRunAttr, ctx_size_in), 40);
        assert_eq!(std::mem::offset_of!(BpfProgTestRunAttr, ctx_size_out), 44);
        assert_eq!(std::mem::offset_of!(BpfProgTestRunAttr, ctx_in), 48);
        assert_eq!(std::mem::offset_of!(BpfProgTestRunAttr, ctx_out), 56);
        assert_eq!(std::mem::offset_of!(BpfProgTestRunAttr, flags), 64);
        assert_eq!(std::mem::offset_of!(BpfProgTestRunAttr, cpu), 68);
        assert_eq!(std::mem::offset_of!(BpfProgTestRunAttr, batch_size), 72);
        assert_eq!(BPF_PROG_TEST_RUN_ATTR_SIZE, 76);
    }

    #[test]
    fn map_lookup_and_obj_info_attr_layouts_match_uapi() {
        assert_eq!(std::mem::size_of::<BpfMapLookupElemAttr>(), 32);
        assert_eq!(std::mem::offset_of!(BpfMapLookupElemAttr, key), 8);
        assert_eq!(std::mem::offset_of!(BpfMapLookupElemAttr, value), 16);
        assert_eq!(std::mem::offset_of!(BpfMapLookupElemAttr, flags), 24);
        assert_eq!(std::mem::size_of::<BpfObjGetInfoByFdAttr>(), 16);
        assert_eq!(std::mem::size_of::<BpfProgInfoPrefix>(), 40);
        assert_eq!(std::mem::offset_of!(BpfProgInfoPrefix, xlated_prog_len), 20);
        assert_eq!(
            std::mem::offset_of!(BpfProgInfoPrefix, xlated_prog_insns),
            32
        );
    }

    #[test]
    fn test_run_input_default_repeat_is_one() {
        let input = TestRunInput::default();
        assert!(input.data.is_empty());
        assert!(input.ctx.is_empty());
        assert_eq!(input.repeat, 1);
    }

    #[test]
    fn load_and_test_run_invalid_program_makes_no_syscall() {
        let maps = HashMap::new();
        for raw in [&[][..], &[0u8, 1u8][..]] {
            let result =
                load_and_test_run(raw, &maps, LoadOptions::default(), TestRunInput::default());
            assert_eq!(result.outcome, KernelOutcome::InvalidProgram);
            assert!(result.log.is_empty());
            assert!(result.retval.is_none());
            assert!(result.data_out.is_none());
            assert!(result.ctx_out.is_none());
            assert!(result.duration.is_none());
            assert!(result.map_values.is_empty());
        }
    }

    #[test]
    fn kernel_test_run_smoke() {
        let maps = HashMap::new();
        let input = TestRunInput {
            data: vec![0u8; 64],
            ctx: vec![0u8; 192],
            repeat: 1,
        };
        match load_and_test_run(&MINIMAL_EXIT, &maps, LoadOptions::default(), input) {
            result if result.outcome == KernelOutcome::Privilege => {
                assert!(result.retval.is_none());
                eprintln!("skipped: the bpf() syscall is not permitted here");
            }
            result if result.outcome == KernelOutcome::Accept => {
                assert_eq!(result.test_run_errno, None);
                assert_eq!(result.retval, Some(0));
                assert!(result.duration.is_some());
                assert!(result.data_out.is_some());
                assert!(result.ctx_out.is_some());
                assert!(result.map_lookup_error.is_none());
            }
            result => panic!("expected accept or privilege, got {:?}", result.outcome),
        }
    }

    #[test]
    fn map_lookup_rejects_empty_sizes_without_syscall() {
        assert_eq!(bpf_map_lookup_elem(-1, 0, 8, 0), Err(-libc::EINVAL));
        assert_eq!(bpf_map_lookup_elem(-1, 4, 0, 0), Err(-libc::EINVAL));
    }
}
