//! Program-type context models (#135).
//!
//! The kernel answers context reads with the program's `is_valid_access`
//! op; this module is the table-driven equivalent for the model. Every
//! rule cites the kernel function it mirrors so a disagreement is easy to
//! check against the source tree:
//!
//! - `__sk_buff`: `bpf_skb_is_valid_access` + `tc_cls_act_is_valid_access`
//!   (sched_cls/sched_act), `cg_skb_is_valid_access` (cgroup_skb) and
//!   `sk_filter_is_valid_access` (socket_filter), `net/core/filter.c`
//! - `xdp_md`: `__is_valid_xdp_access` + `xdp_is_valid_access`
//! - tracepoint: `tp_prog_is_valid_access`, `kernel/trace/bpf_trace.c`
//!
//! Stores go through [`write`]: the kernel runs the same `is_valid_access`
//! tables with `BPF_WRITE`, so only the writable scalar fields (for
//! `__sk_buff`: `cb[]`, and per-type subsets such as `mark`/`priority`/
//! `tstamp`) accept a store. The alignment check mirrors
//! `check_ptr_alignment` (`misaligned context access`) and runs before the
//! field table, like the kernel.
//!
//! Pointer-typed fields (`data`, `data_end`, ...) are reported as
//! [`CtxAccess::Pointer`]: the model has no packet-pointer register type
//! yet, so those cases stay surface gaps instead of being approximated.

use crate::prog_type::ProgType;

/// The context model a program type uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CtxModel {
    /// `struct __sk_buff` as socket_filter sees it.
    SocketFilter,
    /// `struct __sk_buff` as sched_cls/sched_act see it.
    SchedCls,
    /// `struct __sk_buff` as cgroup_skb sees it (`cg_skb_is_valid_access`).
    CgroupSkb,
    /// `struct xdp_md`.
    Xdp,
    /// The raw tracepoint data buffer (`PERF_MAX_TRACE_SIZE`).
    TracePoint,
}

/// Why a context access is not a plain scalar read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CtxError {
    /// The kernel's `is_valid_access` rejects this (off, size) pair; the
    /// caller reports it as `invalid bpf_context access`.
    Invalid,
    /// A store whose offset is not aligned to its size: the kernel's
    /// `check_ptr_alignment` runs before `is_valid_access` and reports
    /// `misaligned context access` (strict-alignment loads).
    Misaligned,
    /// The field exists but is pointer-typed (or otherwise outside the
    /// model): a surface gap, not a verdict.
    Unmodeled(&'static str),
}

/// The result of a valid context read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CtxAccess {
    /// A scalar field (or a narrow read inside a scalar field).
    Scalar,
    /// A pointer-typed field the model cannot represent yet.
    Pointer(&'static str),
}

/// `sizeof(struct __sk_buff)` (`include/uapi/linux/bpf.h`).
const SK_BUFF_SIZE: i32 = 192;
/// `PERF_MAX_TRACE_SIZE` (`include/linux/trace_events.h`).
const PERF_MAX_TRACE_SIZE: i32 = 8192;
/// `sizeof(struct xdp_md)`.
const XDP_MD_SIZE: i32 = 24;

// Offsets inside `struct __sk_buff` (uapi bpf.h, in declaration order).
const SKB_MARK: i32 = 8;
const SKB_QUEUE_MAPPING: i32 = 12;
const SKB_PRIORITY: i32 = 32;
const SKB_TC_INDEX: i32 = 44;
const SKB_CB: std::ops::Range<i32> = 48..68;
const SKB_TC_CLASSID: i32 = 72;
const SKB_DATA: i32 = 76;
const SKB_DATA_END: i32 = 80;
const SKB_REMOTE_IP4: i32 = 92;
const SKB_LOCAL_IP4: i32 = 96;
const SKB_REMOTE_IP6: std::ops::RangeInclusive<i32> = 100..=115;
const SKB_LOCAL_IP6: std::ops::RangeInclusive<i32> = 116..=131;
const SKB_FAMILY_TO_LOCAL_PORT: std::ops::RangeInclusive<i32> = 88..=139;
const SKB_DATA_META: i32 = 140;
const SKB_FLOW_KEYS: i32 = 144;
const SKB_TSTAMP: i32 = 152;
const SKB_WIRE_LEN: i32 = 160;
const SKB_SK: i32 = 168;
const SKB_TSTAMP_TYPE: i32 = 180;
const SKB_PADDING: std::ops::RangeInclusive<i32> = 181..=183;
const SKB_HWTSTAMP: i32 = 184;

// Offsets inside `struct xdp_md`.
const XDP_DATA: i32 = 0;
const XDP_DATA_END: i32 = 4;
const XDP_DATA_META: i32 = 8;
const XDP_EGRESS_IFINDEX: i32 = 20;

/// Resolve a context read `[r1 + off]` of `size` bytes for `prog`.
///
/// The caller has already established that the base register holds the
/// context pointer (not a computed pointer beyond `reg->off`).
pub fn read(prog: ProgType, off: i32, size: u32) -> Result<CtxAccess, CtxError> {
    let Some(model) = prog.ctx_model() else {
        return Err(CtxError::Unmodeled("program type"));
    };
    match model {
        CtxModel::SocketFilter => skb_read(off, size, SkbKind::SocketFilter),
        CtxModel::SchedCls => skb_read(off, size, SkbKind::SchedCls),
        CtxModel::CgroupSkb => skb_read(off, size, SkbKind::CgroupSkb),
        CtxModel::Xdp => xdp_read(off, size),
        CtxModel::TracePoint => tracepoint_read(off, size),
    }
}

/// Validate a context store `[r1 + off] = value` of `size` bytes for
/// `prog`.
///
/// Mirrors `check_ptr_alignment` + `is_valid_access(..., BPF_WRITE)`: the
/// alignment check comes first (`misaligned context access`), then the
/// program type's writable-field table (`invalid bpf_context access`).
/// A program type without a ctx model is a surface gap, not a verdict.
pub fn write(prog: ProgType, off: i32, size: u32) -> Result<(), CtxError> {
    let Some(model) = prog.ctx_model() else {
        return Err(CtxError::Unmodeled("program type"));
    };
    if size == 0 || !matches!(size, 1 | 2 | 4 | 8) {
        return Err(CtxError::Invalid);
    }
    // kernel check_generic_ptr_alignment: byte accesses are always
    // aligned, wider accesses must have an offset aligned to their size
    if size > 1 && off.rem_euclid(size as i32) != 0 {
        return Err(CtxError::Misaligned);
    }
    match model {
        CtxModel::SocketFilter => skb_write(off, size, SkbKind::SocketFilter),
        CtxModel::SchedCls => skb_write(off, size, SkbKind::SchedCls),
        CtxModel::CgroupSkb => skb_write(off, size, SkbKind::CgroupSkb),
        // xdp_is_valid_access rejects every write unless the program is
        // offloaded (rx_queue_index); offload is not modelled
        CtxModel::Xdp => Err(CtxError::Invalid),
        // tp_prog_is_valid_access: `if (type != BPF_READ) return false`
        CtxModel::TracePoint => Err(CtxError::Invalid),
    }
}

/// Which `is_valid_access` wrapper a `struct __sk_buff` model uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SkbKind {
    SocketFilter,
    SchedCls,
    CgroupSkb,
}

/// `sk_filter_is_valid_access` (socket_filter),
/// `tc_cls_act_is_valid_access` (sched_cls/sched_act) and
/// `cg_skb_is_valid_access` (cgroup_skb), all falling through to
/// `bpf_skb_is_valid_access`.
fn skb_read(off: i32, size: u32, kind: SkbKind) -> Result<CtxAccess, CtxError> {
    // bpf_skb_is_valid_access: off must be in the struct, aligned to size.
    if !(0..SK_BUFF_SIZE).contains(&off) || size == 0 || off % size as i32 != 0 {
        return Err(CtxError::Invalid);
    }
    // The wrapper switches reject before calling bpf_skb_is_valid_access.
    match kind {
        SkbKind::SocketFilter => {
            // sk_filter_is_valid_access rejects these offsets outright
            // (reads and writes).
            if matches!(
                off,
                SKB_TC_CLASSID
                    | SKB_DATA
                    | SKB_DATA_META
                    | SKB_DATA_END
                    | SKB_TSTAMP
                    | SKB_WIRE_LEN
                    | SKB_HWTSTAMP
            ) || SKB_FAMILY_TO_LOCAL_PORT.contains(&off)
            {
                return Err(CtxError::Invalid);
            }
        }
        SkbKind::SchedCls => {
            // tc_cls_act_is_valid_access rejects the socket-only block and
            // handles tstamp_type (one byte) itself.
            if SKB_FAMILY_TO_LOCAL_PORT.contains(&off) {
                return Err(CtxError::Invalid);
            }
            if off == SKB_TSTAMP_TYPE {
                return if size == 1 {
                    Ok(CtxAccess::Scalar)
                } else {
                    Err(CtxError::Invalid)
                };
            }
        }
        SkbKind::CgroupSkb => {
            // cg_skb_is_valid_access rejects these unconditionally.
            if matches!(off, SKB_TC_CLASSID | SKB_DATA_META | SKB_WIRE_LEN) {
                return Err(CtxError::Invalid);
            }
        }
    }
    // Pointer-typed fields. `data`/`data_end`/`data_meta` require the
    // 4-byte access (the `size != size_default` arm); `sk` is a 64-bit
    // pointer; `flow_keys` is rejected outright.
    match off {
        SKB_DATA => {
            return if size == 4 {
                Err(CtxError::Unmodeled("__sk_buff.data"))
            } else {
                Err(CtxError::Invalid)
            };
        }
        SKB_DATA_END => {
            return if size == 4 {
                Err(CtxError::Unmodeled("__sk_buff.data_end"))
            } else {
                Err(CtxError::Invalid)
            };
        }
        SKB_DATA_META => {
            return if size == 4 {
                Err(CtxError::Unmodeled("__sk_buff.data_meta"))
            } else {
                Err(CtxError::Invalid)
            };
        }
        SKB_FLOW_KEYS => return Err(CtxError::Invalid),
        SKB_SK => {
            return if size == 8 {
                Err(CtxError::Unmodeled("__sk_buff.sk"))
            } else {
                Err(CtxError::Invalid)
            };
        }
        _ => {}
    }
    // bpf_skb_is_valid_access rejects padding and tstamp_type (the
    // tc_cls_act wrapper handled its own tstamp_type above).
    if off == SKB_TSTAMP_TYPE || SKB_PADDING.contains(&off) {
        return Err(CtxError::Invalid);
    }
    // remote_ip4/local_ip4/remote_ip6/local_ip6 require the 4-byte access
    // (`if (size != size_default) return false`).
    if matches!(off, SKB_REMOTE_IP4 | SKB_LOCAL_IP4)
        || SKB_REMOTE_IP6.contains(&off)
        || SKB_LOCAL_IP6.contains(&off)
    {
        return if size == 4 {
            Ok(CtxAccess::Scalar)
        } else {
            Err(CtxError::Invalid)
        };
    }
    // `cb[0]..cb[4]`: the kernel allows any aligned access (up to 8 bytes)
    // that stays inside the 20-byte control block (`bpf_skb_is_valid_access`
    // `bpf_ctx_range_till(cb[0], cb[4])` arm).
    if SKB_CB.contains(&off) {
        return if off + size as i32 <= SKB_CB.end {
            Ok(CtxAccess::Scalar)
        } else {
            Err(CtxError::Invalid)
        };
    }
    // `tstamp`/`hwtstamp` are 64-bit fields (socket_filter rejected them
    // above).
    if matches!(off, SKB_TSTAMP | SKB_HWTSTAMP) {
        return if size == 8 {
            Ok(CtxAccess::Scalar)
        } else {
            Err(CtxError::Invalid)
        };
    }
    // Narrow reads: bpf_ctx_narrow_access_ok keeps the access inside one
    // 32-bit word (`(off & 3) + size <= 4`).
    if size > 4 || (off % 4) + size as i32 > 4 {
        return Err(CtxError::Invalid);
    }
    Ok(CtxAccess::Scalar)
}

/// The `BPF_WRITE` arm of the `__sk_buff` wrappers. `sk_filter` allows only
/// `cb[]`; `tc_cls_act` allows `mark`, `queue_mapping`, `priority`,
/// `tc_index`, `tc_classid`, `cb[]` and `tstamp`; `cg_skb` allows `mark`,
/// `priority`, `cb[]` and `tstamp` (CAP_BPF, modelled as privileged).
/// `bpf_skb_is_valid_access` then requires size 4 for the scalar fields
/// (the default arm) and size 8 for `tstamp`; `cb[]` accepts any aligned
/// size that stays inside the 20-byte block.
fn skb_write(off: i32, size: u32, kind: SkbKind) -> Result<(), CtxError> {
    if !(0..SK_BUFF_SIZE).contains(&off) {
        return Err(CtxError::Invalid);
    }
    if SKB_CB.contains(&off) {
        return if off + size as i32 <= SKB_CB.end {
            Ok(())
        } else {
            Err(CtxError::Invalid)
        };
    }
    let allowed = match kind {
        SkbKind::SocketFilter => false,
        SkbKind::SchedCls => match off {
            SKB_MARK | SKB_QUEUE_MAPPING | SKB_PRIORITY | SKB_TC_INDEX | SKB_TC_CLASSID => {
                size == 4
            }
            SKB_TSTAMP => size == 8,
            _ => false,
        },
        SkbKind::CgroupSkb => match off {
            SKB_MARK | SKB_PRIORITY => size == 4,
            SKB_TSTAMP => size == 8,
            _ => false,
        },
    };
    if allowed {
        Ok(())
    } else {
        Err(CtxError::Invalid)
    }
}

/// `__is_valid_xdp_access` + `xdp_is_valid_access` (`net/core/filter.c`).
fn xdp_read(off: i32, size: u32) -> Result<CtxAccess, CtxError> {
    if !(0..XDP_MD_SIZE).contains(&off) || off % size as i32 != 0 || size != 4 {
        return Err(CtxError::Invalid);
    }
    match off {
        XDP_DATA => Err(CtxError::Unmodeled("xdp_md.data")),
        XDP_DATA_END => Err(CtxError::Unmodeled("xdp_md.data_end")),
        XDP_DATA_META => Err(CtxError::Unmodeled("xdp_md.data_meta")),
        // Only reachable with `expected_attach_type = BPF_XDP_DEVMAP`,
        // which the model does not carry; treat it as a gap.
        XDP_EGRESS_IFINDEX => Err(CtxError::Unmodeled("xdp_md.egress_ifindex")),
        _ => Ok(CtxAccess::Scalar),
    }
}

/// `tp_prog_is_valid_access` (`kernel/trace/bpf_trace.c`): reads only,
/// `off >= sizeof(void *)`, `off < PERF_MAX_TRACE_SIZE`, aligned.
fn tracepoint_read(off: i32, size: u32) -> Result<CtxAccess, CtxError> {
    let valid_size = matches!(size, 1 | 2 | 4 | 8);
    if !(8..PERF_MAX_TRACE_SIZE).contains(&off) || !valid_size || off % size as i32 != 0 {
        return Err(CtxError::Invalid);
    }
    Ok(CtxAccess::Scalar)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skb_scalar_fields_and_narrow_reads() {
        // u32 fields plus narrow reads inside their word.
        for (off, size) in [(0, 4), (4, 2), (4, 2), (8, 4), (12, 1), (66, 2), (68, 4)] {
            assert_eq!(
                read(ProgType::SchedCls, off, size),
                Ok(CtxAccess::Scalar),
                "off {off} size {size}"
            );
        }
        // 64-bit fields.
        assert_eq!(
            read(ProgType::SchedCls, SKB_TSTAMP, 8),
            Ok(CtxAccess::Scalar)
        );
        assert_eq!(
            read(ProgType::SchedCls, SKB_HWTSTAMP, 8),
            Ok(CtxAccess::Scalar)
        );
        // cross-word and out-of-range accesses
        assert_eq!(
            read(ProgType::SchedCls, 6, 4),
            Err(CtxError::Invalid),
            "crosses a word boundary"
        );
        assert_eq!(read(ProgType::SchedCls, 192, 4), Err(CtxError::Invalid));
        assert_eq!(read(ProgType::SchedCls, -4, 4), Err(CtxError::Invalid));
    }

    #[test]
    fn skb_pointer_fields_are_surface_gaps() {
        assert_eq!(
            read(ProgType::SchedCls, SKB_DATA, 4),
            Err(CtxError::Unmodeled("__sk_buff.data"))
        );
        assert_eq!(
            read(ProgType::SchedCls, SKB_DATA_END, 4),
            Err(CtxError::Unmodeled("__sk_buff.data_end"))
        );
        assert_eq!(
            read(ProgType::SchedCls, SKB_SK, 8),
            Err(CtxError::Unmodeled("__sk_buff.sk"))
        );
        // flow_keys is never accessible
        assert_eq!(
            read(ProgType::SchedCls, SKB_FLOW_KEYS, 8),
            Err(CtxError::Invalid)
        );
        // pointer fields demand their natural width
        assert_eq!(
            read(ProgType::SchedCls, SKB_DATA, 8),
            Err(CtxError::Invalid)
        );
    }

    #[test]
    fn socket_filter_has_its_own_rejections() {
        // tc_classid, the socket-only block, tstamp/wire_len/hwtstamp
        assert_eq!(
            read(ProgType::SocketFilter, SKB_TC_CLASSID, 4),
            Err(CtxError::Invalid)
        );
        assert_eq!(read(ProgType::SocketFilter, 88, 4), Err(CtxError::Invalid));
        assert_eq!(
            read(ProgType::SocketFilter, SKB_TSTAMP, 8),
            Err(CtxError::Invalid)
        );
        // ... while sched_cls accepts the same offsets
        assert_eq!(
            read(ProgType::SchedCls, SKB_TC_CLASSID, 4),
            Ok(CtxAccess::Scalar)
        );
        assert_eq!(
            read(ProgType::SchedCls, SKB_TSTAMP, 8),
            Ok(CtxAccess::Scalar)
        );
        // tstamp_type: one byte for sched_cls, invalid for socket_filter
        assert_eq!(
            read(ProgType::SchedCls, SKB_TSTAMP_TYPE, 1),
            Ok(CtxAccess::Scalar)
        );
        assert_eq!(
            read(ProgType::SchedCls, SKB_TSTAMP_TYPE, 4),
            Err(CtxError::Invalid)
        );
        assert_eq!(
            read(ProgType::SocketFilter, SKB_TSTAMP_TYPE, 1),
            Err(CtxError::Invalid)
        );
    }

    #[test]
    fn xdp_reads() {
        assert_eq!(read(ProgType::Xdp, 12, 4), Ok(CtxAccess::Scalar));
        assert_eq!(read(ProgType::Xdp, 16, 4), Ok(CtxAccess::Scalar));
        assert_eq!(
            read(ProgType::Xdp, XDP_DATA, 4),
            Err(CtxError::Unmodeled("xdp_md.data"))
        );
        assert_eq!(
            read(ProgType::Xdp, XDP_EGRESS_IFINDEX, 4),
            Err(CtxError::Unmodeled("xdp_md.egress_ifindex"))
        );
        // only 32-bit reads, inside the struct
        assert_eq!(read(ProgType::Xdp, 12, 2), Err(CtxError::Invalid));
        assert_eq!(read(ProgType::Xdp, 24, 4), Err(CtxError::Invalid));
    }

    #[test]
    fn tracepoint_reads() {
        assert_eq!(read(ProgType::TracePoint, 8, 8), Ok(CtxAccess::Scalar));
        assert_eq!(read(ProgType::TracePoint, 16, 4), Ok(CtxAccess::Scalar));
        assert_eq!(read(ProgType::TracePoint, 1_000, 8), Ok(CtxAccess::Scalar));
        // off < sizeof(void *) and unaligned reads are rejected
        assert_eq!(read(ProgType::TracePoint, 0, 8), Err(CtxError::Invalid));
        assert_eq!(read(ProgType::TracePoint, 12, 8), Err(CtxError::Invalid));
        assert_eq!(read(ProgType::TracePoint, 8192, 8), Err(CtxError::Invalid));
        assert_eq!(read(ProgType::TracePoint, 16, 16), Err(CtxError::Invalid));
    }

    #[test]
    fn unmodelled_prog_types_report_the_type_gap() {
        assert_eq!(
            read(ProgType::SkLookup, 0, 4),
            Err(CtxError::Unmodeled("program type"))
        );
    }

    #[test]
    fn cgroup_skb_has_its_own_read_table() {
        // cg_skb rejects tc_classid, data_meta and wire_len outright
        assert_eq!(
            read(ProgType::CgroupSkb, SKB_TC_CLASSID, 4),
            Err(CtxError::Invalid)
        );
        assert_eq!(
            read(ProgType::CgroupSkb, SKB_DATA_META, 4),
            Err(CtxError::Invalid)
        );
        assert_eq!(
            read(ProgType::CgroupSkb, SKB_WIRE_LEN, 4),
            Err(CtxError::Invalid)
        );
        // ... while mark/gso_segs/gso_size/hwtstamp/tstamp are readable
        for (off, size) in [(8, 4), (164, 4), (176, 4), (152, 8), (184, 8)] {
            assert_eq!(
                read(ProgType::CgroupSkb, off, size),
                Ok(CtxAccess::Scalar),
                "off {off} size {size}"
            );
        }
        // family is a narrow-readable u32 (no tc_cls_act rejection), the
        // ip fields demand the full 4-byte access, tstamp_type is invalid
        assert_eq!(read(ProgType::CgroupSkb, 88, 2), Ok(CtxAccess::Scalar));
        assert_eq!(
            read(ProgType::CgroupSkb, SKB_REMOTE_IP4, 2),
            Err(CtxError::Invalid)
        );
        assert_eq!(read(ProgType::CgroupSkb, 100, 2), Err(CtxError::Invalid));
        assert_eq!(
            read(ProgType::CgroupSkb, SKB_TSTAMP_TYPE, 1),
            Err(CtxError::Invalid)
        );
        // data stays an unmodelled pointer field, data_end likewise
        assert_eq!(
            read(ProgType::CgroupSkb, SKB_DATA, 4),
            Err(CtxError::Unmodeled("__sk_buff.data"))
        );
        assert_eq!(
            read(ProgType::CgroupSkb, SKB_DATA_END, 4),
            Err(CtxError::Unmodeled("__sk_buff.data_end"))
        );
        // socket_filter rejects data/data_meta/data_end outright
        assert_eq!(
            read(ProgType::SocketFilter, SKB_DATA, 4),
            Err(CtxError::Invalid)
        );
        assert_eq!(
            read(ProgType::SocketFilter, SKB_DATA_META, 4),
            Err(CtxError::Invalid)
        );
    }

    #[test]
    fn skb_writes_follow_the_wrapper_tables() {
        // socket_filter: only cb[] is writable (any aligned size that fits)
        for (off, size) in [
            (48, 1),
            (67, 1),
            (48, 2),
            (66, 2),
            (48, 4),
            (64, 4),
            (48, 8),
            (56, 8),
        ] {
            assert_eq!(
                write(ProgType::SocketFilter, off, size),
                Ok(()),
                "off {off} size {size}"
            );
        }
        // read-only / invalid fields for socket_filter
        for (off, size) in [
            (8, 4),
            (12, 4),
            (44, 4),
            (68, 1),
            (72, 4),
            (76, 4),
            (160, 4),
            (152, 8),
            (184, 8),
        ] {
            assert_eq!(
                write(ProgType::SocketFilter, off, size),
                Err(CtxError::Invalid),
                "off {off} size {size}"
            );
        }
        // cb[] write past its end
        assert_eq!(write(ProgType::SocketFilter, 64, 8), Err(CtxError::Invalid));
        // sched_cls: mark/queue_mapping/priority/tc_index/tc_classid (4),
        // tstamp (8), cb[]
        for off in [8, 12, 32, 44, 72] {
            assert_eq!(write(ProgType::SchedCls, off, 4), Ok(()), "off {off}");
            assert_eq!(write(ProgType::SchedCls, off, 2), Err(CtxError::Invalid));
            // an 8-byte store is either misaligned or the wrong size
            assert!(matches!(
                write(ProgType::SchedCls, off, 8),
                Err(CtxError::Invalid) | Err(CtxError::Misaligned)
            ));
        }
        assert_eq!(write(ProgType::SchedCls, 8, 8), Err(CtxError::Invalid));
        assert_eq!(write(ProgType::SchedCls, 152, 8), Ok(()));
        assert_eq!(write(ProgType::SchedCls, 152, 4), Err(CtxError::Invalid));
        for off in [0, 4, 68, 160, 164, 176, 180, 184, 192] {
            assert_eq!(
                write(ProgType::SchedCls, off, 4),
                Err(CtxError::Invalid),
                "off {off}"
            );
        }
        assert_eq!(write(ProgType::SchedCls, 184, 8), Err(CtxError::Invalid));
        // cgroup_skb: mark/priority/cb/tstamp only
        assert_eq!(write(ProgType::CgroupSkb, 8, 4), Ok(()));
        assert_eq!(write(ProgType::CgroupSkb, 32, 4), Ok(()));
        assert_eq!(write(ProgType::CgroupSkb, 48, 4), Ok(()));
        assert_eq!(write(ProgType::CgroupSkb, 152, 8), Ok(()));
        for (off, size) in [
            (12, 4),
            (44, 4),
            (72, 4),
            (160, 4),
            (164, 4),
            (176, 4),
            (184, 8),
        ] {
            assert_eq!(
                write(ProgType::CgroupSkb, off, size),
                Err(CtxError::Invalid),
                "off {off} size {size}"
            );
        }
    }

    #[test]
    fn ctx_write_alignment_comes_before_the_field_table() {
        // unaligned stores report the check_ptr_alignment wording
        assert_eq!(write(ProgType::SchedCls, 50, 4), Err(CtxError::Misaligned));
        assert_eq!(write(ProgType::SchedCls, 49, 2), Err(CtxError::Misaligned));
        assert_eq!(write(ProgType::SchedCls, 52, 8), Err(CtxError::Misaligned));
        assert_eq!(write(ProgType::SchedCls, 9, 4), Err(CtxError::Misaligned));
        assert_eq!(write(ProgType::SchedCls, -2, 4), Err(CtxError::Misaligned));
        assert_eq!(
            write(ProgType::SocketFilter, 67, 4),
            Err(CtxError::Misaligned)
        );
        // byte accesses are always aligned, then the field table decides
        assert_eq!(write(ProgType::SocketFilter, 47, 1), Err(CtxError::Invalid));
        // aligned but out of range / unsupported width
        assert_eq!(write(ProgType::SchedCls, 192, 4), Err(CtxError::Invalid));
        assert_eq!(write(ProgType::SchedCls, -4, 4), Err(CtxError::Invalid));
        assert_eq!(write(ProgType::SchedCls, 8, 16), Err(CtxError::Invalid));
    }

    #[test]
    fn xdp_tracepoint_and_sklookup_writes() {
        // xdp: every write rejected unless the program is offloaded
        for (off, size) in [(0, 4), (8, 4), (12, 4), (16, 4), (20, 4)] {
            assert_eq!(
                write(ProgType::Xdp, off, size),
                Err(CtxError::Invalid),
                "off {off} size {size}"
            );
        }
        // tracepoint: reads only (tp_prog_is_valid_access type != BPF_READ)
        assert_eq!(write(ProgType::TracePoint, 8, 8), Err(CtxError::Invalid));
        assert_eq!(write(ProgType::TracePoint, 16, 4), Err(CtxError::Invalid));
        assert_eq!(
            write(ProgType::TracePoint, 12, 8),
            Err(CtxError::Misaligned)
        );
        // program type without a ctx model is a surface gap
        assert_eq!(
            write(ProgType::SkLookup, 0, 4),
            Err(CtxError::Unmodeled("program type"))
        );
    }
}
