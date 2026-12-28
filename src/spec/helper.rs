// ── Spec helper-call contracts (issue #112) ─────────────────────────────────

//! The ProgSpec's own helper table. Independent of
//! [`crate::helper`]'s `ArgType`/`RegState` matching: it validates
//! arguments against the spec's dynamic [`SpecValue`] types and
//! declares the R0 result. The helper set mirrors the socket-filter
//! surface the corpus exercises (map family, base scalar helpers,
//! prandom, ringbuf, dynptr; the rest of the kernel's set rejects with
//! "unknown helper").

/// Expected dynamic type of one helper argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpecArg {
    /// A fixed map pointer (CONST_PTR_TO_MAP).
    PtrToMap,
    /// Any stack pointer (key/value/dst buffers).
    PtrToStack,
    /// A stack pointer whose pointed bytes are all initialized (a
    /// key buffer for map_lookup etc. — SP2 initialized-read rule).
    PtrToStackInit { size: u32 },
    /// Any scalar.
    Scalar,
    /// A non-null map value pointer (dynptr_from_mem data).
    PtrToMapValue,
    /// A referenced memory pointer (ringbuf submit/discard).
    PtrToMem,
    /// A stack pointer to an INITIALIZED 16-byte dynptr slot (the
    /// read helpers: dynptr_read/write/data).
    PtrToDynptr,
    /// A stack pointer to a 16-byte dynptr slot that the helper is
    /// about to initialize (dynptr_from_mem's arg4).
    PtrToDynptrW,
}

/// The R0 result of a helper call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpecRet {
    /// The kernel's RET_VOID: the helper leaves R0 uninitialized
    /// (kernel/bpf/verifier.c check_helper_call sets
    /// regs[BPF_REG_0].type = NOT_INIT, #222).
    Uninit,
    /// An unknown scalar.
    UnknownScalar,
    /// An unknown u32 (zero-extended — get_prandom_u32 etc.).
    UnknownU32,
    /// `bpf_get_smp_processor_id` (helper 8): the kernel bounds the
    /// return to `[0, nr_cpu_ids - 1]` (reg_set_urange64, #203).
    CpuId,
    /// A nullable map value pointer; the value size is filled from the
    /// map metadata at the call site.
    MapValueOrNull,
    /// A nullable referenced memory buffer (ringbuf reserve): a fresh
    /// ref id is allocated at the call site.
    MemOrNull,
}

pub(crate) struct SpecHelper {
    pub(crate) args: &'static [SpecArg],
    pub(crate) ret: SpecRet,
}

/// The spec's helper table: id → contract.
pub(crate) fn spec_helper(id: i32) -> Option<&'static SpecHelper> {
    match id {
        // map_lookup_elem(map, key): the key buffer's `key_size` bytes
        // (map metadata) must be initialized
        1 => Some(&SpecHelper {
            args: &[SpecArg::PtrToMap, SpecArg::PtrToStackInit { size: 0 }],
            ret: SpecRet::MapValueOrNull,
        }),
        // map_update_elem(map, key, value, flags) → scalar
        // (kernel RET_INTEGER, kernel/bpf/helpers.c, #222)
        2 => Some(&SpecHelper {
            args: &[
                SpecArg::PtrToMap,
                SpecArg::PtrToStackInit { size: 0 },
                SpecArg::PtrToStackInit { size: 0 },
                SpecArg::Scalar,
            ],
            ret: SpecRet::UnknownScalar,
        }),
        // BPF_FUNC_map_delete_elem (3): map_delete(map, key) → scalar
        // (kernel RET_INTEGER; the key buffer's key_size bytes must be
        // initialized, #171)
        3 => Some(&SpecHelper {
            args: &[SpecArg::PtrToMap, SpecArg::PtrToStackInit { size: 0 }],
            ret: SpecRet::UnknownScalar,
        }),
        // bpf_base_func_proto scalar helpers with no arguments
        // (kernel RET_INTEGER): get_current_pid_tgid (14),
        // get_current_uid_gid (15), get_numa_node_id (42),
        // get_current_cgroup_id (80), jiffies64 (118), plus the ktime
        // family (5, 125, 160, 208). Ids follow
        // include/uapi/linux/bpf.h (#171). get_cgroup_classid (17) is
        // omitted: its prototype varies by program type (SCHED_CLS
        // requires R1 = ctx).
        5 | 14 | 15 | 42 | 80 | 118 | 125 | 160 | 208 => Some(&SpecHelper {
            args: &[],
            ret: SpecRet::UnknownScalar,
        }),
        // BPF_FUNC_get_smp_processor_id: no arguments, the return is
        // bounded to [0, nr_cpu_ids - 1] (#203)
        8 => Some(&SpecHelper {
            args: &[],
            ret: SpecRet::CpuId,
        }),
        // BPF_FUNC_get_current_ancestor_cgroup_id (123):
        // ancestor_cgroup_id(ancestor_level) → scalar (ARG_ANYTHING,
        // RET_INTEGER; #171)
        123 => Some(&SpecHelper {
            args: &[SpecArg::Scalar],
            ret: SpecRet::UnknownScalar,
        }),
        // get_prandom_u32: an unknown u32 (zero-extended) — the kernel
        // returns a 32-bit value, so a narrower range lets signed
        // branch refinement stay precise (computed_ptr_access)
        7 => Some(&SpecHelper {
            args: &[],
            ret: SpecRet::UnknownU32,
        }),
        // ringbuf_reserve(ringbuf_map, size, flags) → nullable
        // referenced mem
        131 => Some(&SpecHelper {
            args: &[SpecArg::PtrToMap, SpecArg::Scalar, SpecArg::Scalar],
            ret: SpecRet::MemOrNull,
        }),
        // ringbuf_submit / ringbuf_discard(mem, flags): releases the
        // reference and returns void (kernel RET_VOID, #222)
        132 | 133 => Some(&SpecHelper {
            args: &[SpecArg::PtrToMem, SpecArg::Scalar],
            ret: SpecRet::Uninit,
        }),
        // dynptr_from_mem(data, size, flags, ptr): initializes the
        // 16-byte dynptr at the stack pointer in arg4 (the slot
        // becomes a dynptr marker) and returns a scalar (kernel
        // RET_INTEGER, #222)
        197 => Some(&SpecHelper {
            args: &[
                SpecArg::PtrToMapValue,
                SpecArg::Scalar,
                SpecArg::Scalar,
                SpecArg::PtrToDynptrW,
            ],
            ret: SpecRet::UnknownScalar,
        }),
        // dynptr_read(dst, len, src_dynptr, offset, flags): the dst
        // buffer's `len` bytes are written by the helper (SP1/SP2:
        // bounds of the dst buffer must be in-frame)
        201 => Some(&SpecHelper {
            args: &[
                SpecArg::PtrToStack,
                SpecArg::Scalar,
                SpecArg::PtrToDynptr,
                SpecArg::Scalar,
                SpecArg::Scalar,
            ],
            ret: SpecRet::UnknownScalar,
        }),
        // dynptr_write(dst_dynptr, offset, src, len, flags)
        202 => Some(&SpecHelper {
            args: &[
                SpecArg::PtrToDynptr,
                SpecArg::Scalar,
                SpecArg::PtrToStack,
                SpecArg::Scalar,
                SpecArg::Scalar,
            ],
            ret: SpecRet::UnknownScalar,
        }),
        // dynptr_data(ptr, offset, len) → nullable referenced slice of
        // the dynptr
        203 => Some(&SpecHelper {
            args: &[SpecArg::PtrToDynptr, SpecArg::Scalar, SpecArg::Scalar],
            ret: SpecRet::MemOrNull,
        }),
        _ => None,
    }
}

#[cfg(test)]
/// Whether the spec knows this helper id — test helper.
pub(crate) fn spec_known_helper(id: i32) -> bool {
    spec_helper(id).is_some()
}

/// The slot index pair of a dynptr stack slot start. The kernel's
/// stack_slot_obj_get_spi requires a constant offset with
/// off < 0 && off % BPF_REG_SIZE == 0 (8-byte aligned, not 16-byte
/// aligned, #216); the 16-byte span is the BPF_DYNPTR_NR_SLOTS = 2
/// slot pair, which must stay inside the frame.
pub(crate) fn dynptr_slots_of(off: i64) -> Option<(usize, usize)> {
    // the dynptr occupies 16 bytes; look up via the byte index
    let idx = spec_stack_base_check(off)?;
    Some((idx / 8, idx / 8 + 1))
}

const fn spec_stack_base_check(off: i64) -> Option<usize> {
    let idx = 512i64 + off;
    if idx >= 0 && idx % 8 == 0 && (idx as usize) + 16 <= 512 {
        Some(idx as usize)
    } else {
        None
    }
}

#[cfg(test)]
/// Does the dynptr at stack offset `off` cover a valid 16-byte slot?
pub(crate) fn dynptr_ok(off: i64) -> bool {
    spec_stack_base_check(off).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helper_set() {
        assert!(spec_known_helper(1));
        assert!(spec_known_helper(3));
        assert!(spec_known_helper(7));
        assert!(spec_known_helper(131));
        assert!(spec_known_helper(197));
        assert!(spec_known_helper(201));
        for id in [14, 15, 42, 80, 118, 123] {
            assert!(spec_known_helper(id), "helper {id}");
        }
        // BPF_FUNC_l3_csum_replace (10) stays unmodelled; the kernel
        // assigns get_numa_node_id to 42 (include/uapi/linux/bpf.h);
        // get_cgroup_classid (17) has a program-type-dependent
        // prototype in the kernel and stays unknown.
        assert!(!spec_known_helper(10));
        assert!(!spec_known_helper(17));
        assert!(!spec_known_helper(0));
        assert!(!spec_known_helper(99));
    }

    #[test]
    fn helper_returns_follow_the_kernel_ret_type() {
        // #222: RET_INTEGER helpers (map_update_elem, dynptr_from_mem,
        // dynptr_read, dynptr_write) return an unknown scalar, and the
        // RET_VOID ringbuf_submit / ringbuf_discard leave R0 uninit.
        for id in [2, 197, 201, 202] {
            let proto = spec_helper(id).unwrap_or_else(|| panic!("helper {id}"));
            assert_eq!(proto.ret, SpecRet::UnknownScalar, "helper {id}");
        }
        for id in [132, 133] {
            let proto = spec_helper(id).unwrap_or_else(|| panic!("helper {id}"));
            assert_eq!(proto.ret, SpecRet::Uninit, "helper {id}");
        }
    }

    #[test]
    fn dynptr_slots() {
        // r10-based offsets: -32 → bytes 480..496 → slots 60,61
        let (a, b) = dynptr_slots_of(-32).unwrap();
        assert_eq!((a, b), (60, 61));
        // -56 → bytes 456 → slots 57,58
        let (a, b) = dynptr_slots_of(-56).unwrap();
        assert_eq!((a, b), (57, 58));
        assert!(dynptr_ok(-32));
        // #216: an 8-byte but not 16-byte aligned slot (fp-40) is valid
        // (kernel stack_slot_obj_get_spi checks off % BPF_REG_SIZE)
        let (a, b) = dynptr_slots_of(-40).unwrap();
        assert_eq!((a, b), (59, 60));
        assert!(dynptr_ok(-40));
        // a slot that is not 8-byte aligned still rejects
        assert!(!dynptr_ok(-36));
        assert!(dynptr_slots_of(-36).is_none());
        assert!(!dynptr_ok(-513));
        assert!(!dynptr_ok(-4)); // too close to the frame top
        assert!(!dynptr_ok(-8)); // 16-byte span does not fit
    }
}
