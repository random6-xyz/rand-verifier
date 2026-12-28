// ── Helper function prototypes (v0.3 Mini) ──────────────────────────────────

use crate::error::VerificationFailure;
use crate::state::{RegState, ScalarBounds, VerifierState, read_reg};

/// Expected type of one helper argument (R1..R5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArgType {
    /// A fixed map pointer (kernel's CONST_PTR_TO_MAP).
    PtrToMap,
    /// A pointer into the stack frame (key/value buffers).
    PtrToStack,
    /// Any scalar value (flags etc.).
    Scalar,
    /// A referenced memory pointer (kernel PTR_TO_MEM, #101): the
    /// argument of the release helpers (ringbuf submit/discard).
    PtrToMem,
    /// A stack pointer covering a 16-byte dynptr slot (kernel
    /// ARG_PTR_TO_DYNPTR, #101).
    PtrToDynptr,
    /// A BTF-typed kernel object pointer (kernel ARG_PTR_TO_BTF_ID,
    /// #101): the kfunc family.
    PtrToBtf,
    /// A non-null map value pointer (the kernel's PTR_TO_MAP_VALUE
    /// argument family — e.g. bpf_dynptr_from_mem's data, #101).
    PtrToMapValue,
}

/// Kfunc prototype: argument types and the R0 result (the mini's view
/// of the kernel's kfunc declarations resolved through the vmlinux
/// BTF; the ids follow the vmlinux BTF of the reference kernel).
pub(crate) struct KfuncPrototype {
    pub(crate) args: &'static [ArgType],
    pub(crate) return_type: RegState,
    pub(crate) acquires_ref: bool,
    pub(crate) releases_ref: bool,
}

/// The kfunc table, keyed by the vmlinux BTF function type id (#101).
/// The kernel rejects every kfunc call for the socket-filter program
/// type ("calling kernel function ... is not allowed" — the kfuncs are
/// registered for the tracing types only), so the accept paths are
/// exercised by the unit tests; the fixtures stay on the reject side.
pub(crate) fn kfunc_prototype(btf_id: i32) -> Option<&'static KfuncPrototype> {
    match btf_id {
        // bpf_obj_drop(obj) → void: releases the reference (kernel
        // btf_kfunc_id_set + KF_RELEASE)
        94599 => Some(&KfuncPrototype {
            args: &[ArgType::PtrToBtf],
            return_type: UNKNOWN_SCALAR_ZERO,
            acquires_ref: false,
            releases_ref: true,
        }),
        // bpf_kptr_xchg(map, ptr) → the old kptr: acquires a reference
        // to the stored object
        94041 => Some(&KfuncPrototype {
            args: &[ArgType::PtrToMap, ArgType::PtrToBtf],
            return_type: RegState::PtrToBtfId {
                btf_id: 0,
                ref_obj_id: 0,
            },
            acquires_ref: true,
            releases_ref: false,
        }),
        // bpf_refcount_acquire(obj) → obj with a new reference
        94881 => Some(&KfuncPrototype {
            args: &[ArgType::PtrToBtf],
            return_type: RegState::PtrToBtfId {
                btf_id: 0,
                ref_obj_id: 0,
            },
            acquires_ref: true,
            releases_ref: false,
        }),
        _ => None,
    }
}

/// Argument kind of the runtime kfunc contract (the BTF signature reduced
/// to the checks the sanitizing executor can actually perform).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KfuncArgKind {
    /// A referenced BTF object pointer (kernel `ARG_PTR_TO_BTF_ID` with a
    /// live `ref_obj_id`).
    BtfObject,
    /// A BTF object pointer or the NULL constant (kernel
    /// `ARG_PTR_TO_BTF_ID_OR_NULL` — `bpf_kptr_xchg`'s second argument).
    BtfObjectOrNull,
    /// A writable pointer to an 8-byte kptr field inside a map value or
    /// the BPF stack (kernel `ARG_KPTR_XCHG_DEST`).
    KptrDest,
}

/// R0 after the call (the runtime subset of `enum bpf_ret_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KfuncReturnKind {
    /// `RET_VOID`: R0 stays uninitialized.
    Void,
    /// `RET_PTR_TO_BTF_ID_OR_NULL`: a BTF object pointer or NULL.
    BtfObjectOrNull,
}

/// What the call does to the reference graph (kernel `KF_ACQUIRE` /
/// `KF_RELEASE` plus the argument semantics of `bpf_kptr_xchg`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KfuncOp {
    /// Drop the reference held by argument 1 (`bpf_obj_drop`).
    RefDrop,
    /// Add one reference to argument 1 and return the same object
    /// (`bpf_refcount_acquire`; the kernel's `refcount_inc_not_zero`
    /// failure is not modeled — the runtime object table never observes
    /// a live object with a zero refcount).
    RefAcquire,
    /// Move argument 2's reference into the kptr destination and return
    /// the object that was stored there (or NULL) — `bpf_kptr_xchg`.
    KptrXchg,
}

/// Runtime execution contract of one kfunc: the argument kinds, the R0
/// kind and the reference operation. This is the executable counterpart of
/// [`kfunc_prototype`]; both tables are keyed by the same vmlinux BTF ids
/// and the `kfunc_runtime_contracts_match_the_prototype_table` test keeps
/// them in sync.
pub(crate) struct KfuncRuntimeContract {
    pub(crate) args: &'static [KfuncArgKind],
    pub(crate) ret: KfuncReturnKind,
    pub(crate) op: KfuncOp,
}

/// The runtime kfunc contracts (BTF signature of each entry in
/// [`kfunc_prototype`]).
///
/// `bpf_kptr_xchg` diverges from the mini table on purpose: the kernel's
/// first argument is `ARG_KPTR_XCHG_DEST` (a pointer to the kptr field, not
/// the map object itself), so the runtime checks the destination as a
/// writable map-value/stack pointer.
pub(crate) fn kfunc_runtime_contract(btf_id: i32) -> Option<&'static KfuncRuntimeContract> {
    match btf_id {
        // bpf_obj_drop(obj) → void: frees the allocation (KF_RELEASE).
        94599 => Some(&KfuncRuntimeContract {
            args: &[KfuncArgKind::BtfObject],
            ret: KfuncReturnKind::Void,
            op: KfuncOp::RefDrop,
        }),
        // bpf_kptr_xchg(dst, ptr) → old kptr: xchg of a kptr field, the
        // second argument is nullable and released into the slot.
        94041 => Some(&KfuncRuntimeContract {
            args: &[KfuncArgKind::KptrDest, KfuncArgKind::BtfObjectOrNull],
            ret: KfuncReturnKind::BtfObjectOrNull,
            op: KfuncOp::KptrXchg,
        }),
        // bpf_refcount_acquire(obj) → obj with a new reference.
        94881 => Some(&KfuncRuntimeContract {
            args: &[KfuncArgKind::BtfObject],
            ret: KfuncReturnKind::BtfObjectOrNull,
            op: KfuncOp::RefAcquire,
        }),
        _ => None,
    }
}

/// Whether the helper acquires a reference into R0 (kernel
/// RET_PTR_TO_MEM_OR_NULL with the acquire semantics, #101).
pub(crate) fn helper_acquires_ref(id: i32) -> bool {
    matches!(id, 131)
}

/// Whether the helper releases the reference passed in R1 (kernel
/// ARG_PTR_TO_MEM | OBJ_RELEASE, #101).
pub(crate) fn helper_releases_ref(id: i32) -> bool {
    matches!(id, 132 | 133)
}

/// The R0 result of a helper call (the modeled subset of the kernel's
/// `bpf_func_proto.ret_type`). Most helpers return a fixed abstract
/// state; `bpf_get_smp_processor_id` (helper 8) is bounded by the
/// environment's CPU count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HelperReturn {
    /// A fixed abstract register state, independent of the environment.
    Fixed(RegState),
    /// `bpf_get_smp_processor_id` (helper 8): the kernel bounds the
    /// return to `[0, nr_cpu_ids - 1]` (kernel/bpf/verifier.c
    /// `case BPF_FUNC_get_smp_processor_id: reg_set_urange64(ret, 0,
    /// nr_cpu_ids - 1)`), so the range depends on the modeled CPU count.
    CpuId,
    /// The kernel's RET_VOID: the helper leaves R0 uninitialized
    /// (kernel/bpf/verifier.c check_helper_call sets
    /// regs[BPF_REG_0].type = NOT_INIT, #222).
    Uninit,
}

impl HelperReturn {
    /// The abstract R0 state under the modeled CPU count (`nr_cpu_ids`).
    pub(crate) fn resolve(self, nr_cpu_ids: u32) -> RegState {
        match self {
            HelperReturn::Fixed(state) => state,
            HelperReturn::CpuId => RegState::Scalar(ScalarBounds::from_unsigned(
                0,
                u64::from(nr_cpu_ids.saturating_sub(1)),
            )),
            HelperReturn::Uninit => RegState::Uninit,
        }
    }
}

/// Helper function prototype: argument types and the register state
/// placed in R0 after the call (cf. the kernel's bpf_func_proto).
pub(crate) struct HelperPrototype {
    pub(crate) args: &'static [ArgType],
    pub(crate) return_type: HelperReturn,
}

/// The register state after a helper with an unknown scalar return
/// (the kernel's RET_INTEGER family — the full range, so every
/// concrete return value is covered).
const UNKNOWN_SCALAR: RegState = RegState::Scalar(ScalarBounds::unknown());

/// The scalar constant 0 (the void kfunc return, bpf_obj_drop).
const UNKNOWN_SCALAR_ZERO: RegState = RegState::Scalar(ScalarBounds::constant(0));

/// Helper return for the unknown scalar family (the kernel's
/// RET_INTEGER).
const UNKNOWN_SCALAR_RET: HelperReturn = HelperReturn::Fixed(UNKNOWN_SCALAR);

/// ringbuf_submit / ringbuf_discard: (mem, flags) → void. The kernel
/// declares RET_VOID (kernel/bpf/ringbuf.c), so R0 is left
/// uninitialized after the call (#222).
const RINGBUF_RELEASE: HelperPrototype = HelperPrototype {
    args: &[ArgType::PtrToMem, ArgType::Scalar],
    return_type: HelperReturn::Uninit,
};

/// The helper table: id → prototype (#28). The immediate of a
/// `BPF_JMP|BPF_CALL` instruction is the helper id (kernel convention);
/// BPF-to-BPF calls are rejected at decode time.
pub(crate) fn helper_prototype(id: i32) -> Option<&'static HelperPrototype> {
    match id {
        // BPF_FUNC_map_lookup_elem: map_lookup(map, key)
        1 => Some(&HelperPrototype {
            args: &[ArgType::PtrToMap, ArgType::PtrToStack],
            // the value size is filled from R1's map metadata at the
            // call site (the kernel builds the return from the map)
            return_type: HelperReturn::Fixed(RegState::PtrToMapValueOrNull {
                value_size: 0,
                id: 0,
            }),
        }),
        // BPF_FUNC_map_update_elem: map_update(map, key, value, flags)
        // → scalar (kernel RET_INTEGER, kernel/bpf/helpers.c: it can
        // fail with -EINVAL/-ENOMEM, #222)
        2 => Some(&HelperPrototype {
            args: &[
                ArgType::PtrToMap,
                ArgType::PtrToStack,
                ArgType::PtrToStack,
                ArgType::Scalar,
            ],
            return_type: UNKNOWN_SCALAR_RET,
        }),
        // BPF_FUNC_map_delete_elem: map_delete(map, key) → scalar
        // (kernel RET_INTEGER; the dynamic key-buffer contract is
        // checked in exec::check_map_helper_args, #171)
        3 => Some(&HelperPrototype {
            args: &[ArgType::PtrToMap, ArgType::PtrToStack],
            return_type: UNKNOWN_SCALAR_RET,
        }),
        // BPF_FUNC_ktime_get_ns: no arguments, unknown u64 scalar
        // (kernel RET_INTEGER, bpf_base_func_proto)
        5 => Some(&HelperPrototype {
            args: &[],
            return_type: UNKNOWN_SCALAR_RET,
        }),
        // BPF_FUNC_get_prandom_u32: no arguments, unknown u32 scalar
        7 => Some(&HelperPrototype {
            args: &[],
            return_type: UNKNOWN_SCALAR_RET,
        }),
        // BPF_FUNC_get_smp_processor_id: no arguments; the kernel
        // bounds the return to [0, nr_cpu_ids - 1]
        // (reg_set_urange64(ret, 0, nr_cpu_ids - 1), #203), so on a
        // 1-CPU guest R0 is the constant 0.
        8 => Some(&HelperPrototype {
            args: &[],
            return_type: HelperReturn::CpuId,
        }),
        // bpf_base_func_proto scalar helpers with no arguments
        // (kernel RET_INTEGER): get_current_pid_tgid (14),
        // get_current_uid_gid (15), get_numa_node_id (42),
        // get_current_cgroup_id (80), jiffies64 (118). The ids follow
        // include/uapi/linux/bpf.h (#171); note
        // BPF_FUNC_l3_csum_replace is 10 and stays unmodelled.
        // get_cgroup_classid (17) is deliberately not here: its
        // prototype depends on the program type (SCHED_CLS requires
        // R1 = ctx in tc_cls_act_func_proto, the CAP_BPF base proto
        // takes no argument).
        14 | 15 | 42 | 80 | 118 => Some(&HelperPrototype {
            args: &[],
            return_type: UNKNOWN_SCALAR_RET,
        }),
        // BPF_FUNC_get_current_ancestor_cgroup_id (123):
        // ancestor_cgroup_id(ancestor_level) → scalar (ARG_ANYTHING,
        // RET_INTEGER; bpf_base_func_proto, #171)
        123 => Some(&HelperPrototype {
            args: &[ArgType::Scalar],
            return_type: UNKNOWN_SCALAR_RET,
        }),
        // BPF_FUNC_ringbuf_reserve: reserve(ringbuf_map, size, flags)
        // → PTR_TO_MEM_OR_NULL with a fresh reference (#101; the ref
        // id is assigned at the call site)
        131 => Some(&HelperPrototype {
            args: &[ArgType::PtrToMap, ArgType::Scalar, ArgType::Scalar],
            return_type: HelperReturn::Fixed(RegState::PtrToMemOrNull {
                id: 0,
                parent_id: 0,
                size: 0,
            }),
        }),
        // BPF_FUNC_dynptr_from_mem (197): from_mem(data, size, flags,
        // ptr) — initializes the 16-byte dynptr at the stack pointer in
        // arg4 (kernel ARG_PTR_TO_DYNPTR | DYNPTR_TYPE_LOCAL, #101)
        197 => Some(&HelperPrototype {
            args: &[
                ArgType::PtrToMapValue,
                ArgType::Scalar,
                ArgType::Scalar,
                ArgType::PtrToDynptr,
            ],
            return_type: UNKNOWN_SCALAR_RET,
        }),
        // BPF_FUNC_dynptr_read (201): read(dst, len, src_dynptr,
        // offset, flags) — copies out of the dynptr into the dst
        // buffer (initialized by the helper)
        201 => Some(&HelperPrototype {
            args: &[
                ArgType::PtrToStack,
                ArgType::Scalar,
                ArgType::PtrToDynptr,
                ArgType::Scalar,
                ArgType::Scalar,
            ],
            return_type: UNKNOWN_SCALAR_RET,
        }),
        // BPF_FUNC_dynptr_write (202): write(dst_dynptr, offset, src,
        // len, flags) — copies the src buffer into the dynptr
        202 => Some(&HelperPrototype {
            args: &[
                ArgType::PtrToDynptr,
                ArgType::Scalar,
                ArgType::PtrToStack,
                ArgType::Scalar,
                ArgType::Scalar,
            ],
            return_type: UNKNOWN_SCALAR_RET,
        }),
        // BPF_FUNC_dynptr_data (203): data(ptr, offset, len) → a
        // nullable referenced slice of the dynptr (kernel
        // RET_PTR_TO_DYNPTR_MEM_OR_NULL, #101); the id is filled at the
        // call site
        203 => Some(&HelperPrototype {
            args: &[ArgType::PtrToDynptr, ArgType::Scalar, ArgType::Scalar],
            return_type: HelperReturn::Fixed(RegState::PtrToMemOrNull {
                id: 0,
                parent_id: 0,
                size: 0,
            }),
        }),
        // BPF_FUNC_ringbuf_submit / BPF_FUNC_ringbuf_discard:
        // submit(mem, flags) — releases the reference in R1 and
        // returns 0 (RET_VOID)
        132 | 133 => Some(&RINGBUF_RELEASE),
        // BPF_FUNC_ktime_get_boot_ns (125), BPF_FUNC_ktime_get_coarse_ns
        // (160), BPF_FUNC_ktime_get_tai_ns (208): no-argument
        // scalar-returning helpers of the socket-filter set
        // (net/core/filter.c: sk_filter_func_proto +
        // bpf_sk_base_func_proto). The fuzzer's mutator rewrites the
        // call immediate to any helper id, and the kernel accepts every
        // helper in the set — mini must mirror the set instead of
        // reporting "unknown helper" for valid ids (campaign finding
        // mseed-65537-4391: call 8 was rejected by mini, accepted by
        // the kernel).
        125 | 160 | 208 => Some(&HelperPrototype {
            args: &[],
            return_type: UNKNOWN_SCALAR_RET,
        }),
        _ => None,
    }
}

/// Does the actual register state satisfy the expected argument type?
fn arg_matches(expected: ArgType, actual: RegState) -> bool {
    matches!(
        (expected, actual),
        (ArgType::PtrToMap, RegState::PtrToMap { .. })
            | (ArgType::PtrToStack, RegState::PtrToStack { .. })
            | (ArgType::PtrToMem, RegState::PtrToMem { .. })
            | (ArgType::PtrToDynptr, RegState::PtrToStack { .. })
            | (ArgType::PtrToBtf, RegState::PtrToBtfId { .. })
            | (ArgType::PtrToMapValue, RegState::PtrToMapValue { .. })
            | (ArgType::Scalar, RegState::Scalar(_))
    )
}

/// The zero-based `(mem_arg, size_arg)` argument-index pair of a helper
/// whose memory argument is paired with an `ARG_MEM_SIZE_OR_ZERO` size
/// argument (kernel `bpf_func_proto`): `bpf_dynptr_from_mem` (197) and
/// `bpf_dynptr_read` (201) take the buffer in R1 with the length in R2,
/// `bpf_dynptr_write` (202) the buffer in R3 with the length in R4.
///
/// The kernel's `check_helper_mem_access` default branch accepts a constant
/// NULL pointer for such an argument when the access size is 0
/// (`zero_size_allowed && access_size == 0 && bpf_register_is_null(reg)`,
/// #233).
pub(crate) fn mem_size_or_zero_args(id: i32) -> Option<(usize, usize)> {
    match id {
        197 | 201 => Some((0, 1)),
        202 => Some((2, 3)),
        _ => None,
    }
}

/// The kernel's `bpf_register_is_null`: a scalar known to be the constant 0.
fn is_null_scalar(actual: RegState) -> bool {
    matches!(actual, RegState::Scalar(b) if b.is_constant() && b.smin == 0)
}

/// Whether argument `index` is the memory buffer of a `size-or-zero` pair
/// whose size argument holds the constant 0 (#233): the kernel's
/// `check_helper_mem_access` accepts the constant NULL pointer then.
fn null_zero_size_arg(
    pc: u32,
    index: usize,
    expected: ArgType,
    actual: RegState,
    size_or_zero: Option<(usize, usize)>,
    state: &VerifierState,
) -> bool {
    let Some((mem_arg, size_arg)) = size_or_zero else {
        return false;
    };
    // only the pointer-typed memory arguments take part in the rule
    if mem_arg != index
        || !is_null_scalar(actual)
        || !matches!(
            expected,
            ArgType::PtrToStack | ArgType::PtrToMem | ArgType::PtrToMapValue
        )
    {
        return false;
    }
    read_reg(pc, state, (size_arg + 1) as u8).is_ok_and(is_null_scalar)
}

/// Validate R1..R5 against the helper's argument types, mirroring the
/// kernel's check_helper_call (#28).
pub(crate) fn check_helper_args(
    pc: u32,
    id: i32,
    helper: &HelperPrototype,
    state: &VerifierState,
) -> Result<(), VerificationFailure> {
    check_call_args(pc, helper.args, state, mem_size_or_zero_args(id))
}

/// Validate the R1..R5 registers against the argument types (shared by
/// the helper table and the kfunc table, #101). `size_or_zero` names the
/// `ARG_MEM_SIZE_OR_ZERO` memory/size argument pair of a helper (#233).
pub(crate) fn check_call_args(
    pc: u32,
    args: &[ArgType],
    state: &VerifierState,
    size_or_zero: Option<(usize, usize)>,
) -> Result<(), VerificationFailure> {
    for (i, expected) in args.iter().enumerate() {
        let reg = (i + 1) as u8; // R1..R5
        let actual = read_reg(pc, state, reg)?;
        if arg_matches(*expected, actual)
            || null_zero_size_arg(pc, i, *expected, actual, size_or_zero, state)
        {
            continue;
        }
        return Err(VerificationFailure::new(
            pc,
            format!(
                "helper arg {}: r{} has type {}, expected {:?}",
                i + 1,
                reg,
                actual,
                expected
            ),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helper_table_ids_match_uapi_bpf_h() {
        // include/uapi/linux/bpf.h: map_delete_elem (3), the
        // no-argument bpf_base_func_proto scalar helpers, and
        // get_current_ancestor_cgroup_id (123).
        let delete = helper_prototype(3).expect("map_delete_elem");
        assert_eq!(delete.args, &[ArgType::PtrToMap, ArgType::PtrToStack]);
        assert_eq!(delete.return_type, UNKNOWN_SCALAR_RET);

        for id in [14, 15, 42, 80, 118] {
            let proto = helper_prototype(id).unwrap_or_else(|| panic!("helper {id}"));
            assert!(proto.args.is_empty(), "helper {id}");
            assert_eq!(proto.return_type, UNKNOWN_SCALAR_RET, "helper {id}");
        }

        let ancestor = helper_prototype(123).expect("get_current_ancestor_cgroup_id");
        assert_eq!(ancestor.args, &[ArgType::Scalar]);
        assert_eq!(ancestor.return_type, UNKNOWN_SCALAR_RET);

        // helper 8 (bpf_get_smp_processor_id) is bounded by nr_cpu_ids
        let smp = helper_prototype(8).expect("get_smp_processor_id");
        assert!(smp.args.is_empty());
        assert_eq!(smp.return_type, HelperReturn::CpuId);
        assert_eq!(
            smp.return_type.resolve(1),
            RegState::Scalar(ScalarBounds::constant(0))
        );
        assert_eq!(
            smp.return_type.resolve(4),
            RegState::Scalar(ScalarBounds::from_unsigned(0, 3))
        );

        // l3_csum_replace is 10 and remains unmodelled; get_numa_node_id
        // is 42 (not 10); get_cgroup_classid (17) has a program-type-
        // dependent prototype and stays unmodelled as well.
        assert!(helper_prototype(10).is_none());
        assert!(helper_prototype(17).is_none());
        assert!(helper_prototype(42).is_some());
        assert!(helper_prototype(99).is_none());
    }

    #[test]
    fn helper_return_types_follow_the_kernel_ret_type() {
        // #222: RET_INTEGER helpers (map_update_elem, dynptr_from_mem,
        // dynptr_read, dynptr_write) return an unknown scalar, and the
        // RET_VOID ringbuf_submit / ringbuf_discard leave R0 uninit.
        for id in [2, 197, 201, 202] {
            let proto = helper_prototype(id).unwrap_or_else(|| panic!("helper {id}"));
            assert_eq!(proto.return_type, UNKNOWN_SCALAR_RET, "helper {id}");
            assert_eq!(
                proto.return_type.resolve(1),
                RegState::Scalar(ScalarBounds::unknown()),
                "helper {id}"
            );
        }
        for id in [132, 133] {
            let proto = helper_prototype(id).unwrap_or_else(|| panic!("helper {id}"));
            assert_eq!(proto.return_type, HelperReturn::Uninit, "helper {id}");
            assert_eq!(
                proto.return_type.resolve(1),
                RegState::Uninit,
                "helper {id}"
            );
        }
    }

    #[test]
    fn kfunc_runtime_contracts_match_the_prototype_table() {
        // Every modeled kfunc needs both a mini prototype and a runtime
        // contract; the acquire/release flags must agree with the
        // runtime operation.
        for btf_id in [94041, 94599, 94881] {
            let proto = kfunc_prototype(btf_id).unwrap_or_else(|| panic!("proto {btf_id}"));
            let contract =
                kfunc_runtime_contract(btf_id).unwrap_or_else(|| panic!("contract {btf_id}"));
            match contract.op {
                KfuncOp::RefDrop => {
                    assert!(proto.releases_ref, "{btf_id}");
                    assert!(!proto.acquires_ref, "{btf_id}");
                    assert_eq!(contract.ret, KfuncReturnKind::Void, "{btf_id}");
                }
                KfuncOp::RefAcquire | KfuncOp::KptrXchg => {
                    assert!(proto.acquires_ref, "{btf_id}");
                    assert!(!proto.releases_ref, "{btf_id}");
                    assert_eq!(contract.ret, KfuncReturnKind::BtfObjectOrNull, "{btf_id}");
                }
            }
        }
        assert_eq!(
            kfunc_runtime_contract(94041).unwrap().args,
            &[KfuncArgKind::KptrDest, KfuncArgKind::BtfObjectOrNull]
        );
        assert_eq!(
            kfunc_runtime_contract(94881).unwrap().args,
            &[KfuncArgKind::BtfObject]
        );
        // An id outside the table is not a kfunc surface at all.
        assert!(kfunc_runtime_contract(12345).is_none());
    }
}
