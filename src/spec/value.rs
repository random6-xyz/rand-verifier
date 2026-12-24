// ── Spec value model: dynamic types + u64 interval arithmetic ───────────────

//! The ProgSpec value model (issue #112). Independent of mini's
//! [`crate::state::ScalarBounds`] (four signed/unsigned ranges plus a
//! tnum): the spec tracks ONE wrapping-aware u64 interval per scalar
//! and a small set of dynamic pointer types, matching the SpecCheck
//! style (SOSP '25 Veritas).
//!
//! All interval arithmetic is module-2^64 and *sound*: the result
//! interval always contains every concrete wrap-round result, falling
//! back to the full range where an exact single interval does not
//! exist.
//!
//! The bitwise operators fold tnum-derived bit constraints into their
//! interval result (issue #174), like the kernel's `reg_bounds_sync`:
//! the input interval is lifted to the covering tnum, the kernel tnum
//! operator is applied, and its enclosing interval is intersected with
//! the interval-only bounds. A tnum also rides next to the interval so
//! bit-level operations (OR/AND, JSET refinement) stay precise like the
//! kernel's `var_off`.

use crate::tnum::Tnum;
/// The dynamic value of one register or spilled slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum SpecValue {
    /// Never written (kernel's NOT_INIT).
    Uninit,
    /// A u64 interval `[lo, hi]` plus the bit-level tnum (invariant:
    /// `lo <= hi`, and both abstractions contain the same concrete values).
    Scalar { lo: u64, hi: u64, tnum: Tnum },
    /// Stack pointer, offset interval relative to R10 (valid access
    /// range `[-512, 0)`). `frameno` identifies the frame the pointer
    /// belongs to (0 = main; caller stack pointers passed into a callee
    /// keep their caller's frameno, like the kernel's `reg->frameno`).
    PtrToStack { lo: i64, hi: i64, frameno: u8 },
    /// Context pointer, with the fixed offset accumulated by
    /// `ctx += k` (kernel `reg->off`, #135).
    PtrToCtx { off: i64 },
    /// A fixed map pointer (CONST_PTR_TO_MAP).
    PtrToMap {
        key_size: u32,
        value_size: u32,
        map_type: u8,
    },
    /// A non-null map value pointer with an offset interval inside the
    /// value.
    PtrToMapValue { lo: i64, hi: i64, size: u32 },
    /// A nullable map value pointer — must pass a NULL check before
    /// use. `id` links aliases: a NULL check on one refines them all
    /// (kernel mark_ptr_or_null_regs).
    PtrToMapValueOrNull { size: u32, id: u32 },
    /// A referenced memory buffer (ringbuf reserve / dynptr slice).
    PtrToMem {
        lo: i64,
        hi: i64,
        size: u32,
        id: u32,
    },
    /// The nullable acquire result.
    PtrToMemOrNull { size: u32, id: u32 },
    /// The address of a static subprogram (kernel PTR_TO_FUNC), loaded
    /// by a BPF_PSEUDO_FUNC ldimm64. Carries the subprogram entry pc.
    PtrToFunc { subprog_pc: u32 },
}

/// A scalar interval — the wrapping-aware u64 interval.
pub(crate) type Range = (u64, u64);

impl SpecValue {
    /// The full unknown scalar.
    pub(crate) fn unknown_scalar() -> Self {
        SpecValue::Scalar {
            lo: 0,
            hi: u64::MAX,
            tnum: Tnum::unknown(),
        }
    }

    /// A constant scalar.
    pub(crate) fn const_scalar(v: u64) -> Self {
        SpecValue::Scalar {
            lo: v,
            hi: v,
            tnum: Tnum::constant(v),
        }
    }

    /// A scalar interval with the tightest tnum covering `[lo, hi]`.
    pub(crate) fn scalar_range(lo: u64, hi: u64) -> Self {
        SpecValue::Scalar {
            lo,
            hi,
            tnum: Tnum::from_range(lo, hi),
        }
    }

    /// A scalar with an explicit tnum. The interval is tightened by the
    /// tnum's known-bit bounds (`value`..`value|mask`), so the two
    /// abstractions stay consistent.
    pub(crate) fn scalar_with_tnum(lo: u64, hi: u64, tnum: Tnum) -> Self {
        SpecValue::Scalar {
            lo: lo.max(tnum.value),
            hi: hi.min(tnum.value | tnum.mask),
            tnum,
        }
    }

    /// Intersect an existing scalar's tnum with the new interval (a
    /// sound refinement: every old value in the interval is still
    /// covered by both).
    pub(crate) fn refine_scalar(&self, lo: u64, hi: u64) -> Self {
        let tnum = match self {
            SpecValue::Scalar { tnum, .. } => tnum.intersect(Tnum::from_range(lo, hi)),
            _ => Tnum::from_range(lo, hi),
        };
        SpecValue::scalar_with_tnum(lo, hi, tnum)
    }

    pub(crate) fn is_scalar(&self) -> bool {
        matches!(self, SpecValue::Scalar { .. })
    }

    pub(crate) fn as_scalar(&self) -> Option<Range> {
        match self {
            SpecValue::Scalar { lo, hi, .. } => Some((*lo, *hi)),
            _ => None,
        }
    }

    pub(crate) fn scalar_tnum(&self) -> Option<Tnum> {
        match self {
            SpecValue::Scalar { tnum, .. } => Some(*tnum),
            _ => None,
        }
    }

    pub(crate) fn is_pointer(&self) -> bool {
        matches!(
            self,
            SpecValue::PtrToStack { .. }
                | SpecValue::PtrToCtx { .. }
                | SpecValue::PtrToMap { .. }
                | SpecValue::PtrToMapValue { .. }
                | SpecValue::PtrToMapValueOrNull { .. }
                | SpecValue::PtrToMem { .. }
                | SpecValue::PtrToMemOrNull { .. }
                | SpecValue::PtrToFunc { .. }
        )
    }
}

// ── 64-bit interval arithmetic (wrapping, sound) ───────────────────────────-

/// The pointwise image of `[a0,a1] ⊞ [b0,b1]` under 64-bit wrapping
/// addition, as a single interval when it is one, the full range
/// otherwise.
pub fn rng_add(a: Range, b: Range) -> Range {
    let lo = a.0 as u128 + b.0 as u128;
    let hi = a.1 as u128 + b.1 as u128;
    if lo >> 64 == hi >> 64 {
        (lo as u64, hi as u64)
    } else {
        (0, u64::MAX)
    }
}

/// Wrapping subtraction: `[a0,a1] ⊟ [b0,b1] = [a0-b1, a1-b0]`.
pub fn rng_sub(a: Range, b: Range) -> Range {
    let lo = a.0 as i128 - b.1 as i128;
    let hi = a.1 as i128 - b.0 as i128;
    // map the i128 span [lo, hi] into u64 wrapping; a single interval
    // survives iff the span is < 2^64 and fits in one 2^64 block
    let span = hi - lo;
    if span < (1i128 << 64) {
        // one block: the interval [lo, hi] may straddle 0 — first shift
        // into a canonical long position, then fold
        let folded_lo = ((lo.rem_euclid(1i128 << 64)) as u64) as i128;
        let folded_hi = folded_lo + span;
        if folded_hi < (1i128 << 64) {
            (folded_lo as u64, folded_hi as u64)
        } else {
            (0, u64::MAX)
        }
    } else {
        (0, u64::MAX)
    }
}

/// The enclosing interval of a tnum: `[value, value | mask]`.
fn tnum_interval(t: Tnum) -> Range {
    (t.value, t.value | t.mask)
}

/// The covering tnum of an interval: every value in `[lo, hi]`
/// satisfies [`Tnum::from_range`].
fn range_tnum(r: Range) -> Tnum {
    Tnum::from_range(r.0, r.1)
}

/// Bitwise AND with tnum-derived bit constraints (kernel
/// `tnum_and` + `reg_bounds_sync`): the result keeps every known-one
/// bit of both operands (`t.value` is a sound lower bound), while the
/// upper bound is the tighter of the interval bound `min(a1, b1)` and
/// the tnum's possible-one mask.
pub fn rng_and(a: Range, b: Range) -> Range {
    let t = range_tnum(a).and(range_tnum(b));
    let (t_lo, t_hi) = tnum_interval(t);
    (t_lo, a.1.min(b.1).min(t_hi))
}

/// Bitwise OR with tnum-derived bit constraints (kernel `tnum_or` +
/// `reg_bounds_sync`): the lower bound is `max(a0, b0)` (OR never
/// clears a set bit, so `x|y >= max(x,y)`) lifted by the tnum's known
/// ones; the upper bound is the tnum's possible-one mask instead of
/// the full range. (`a.0 | b.0` is unsound: a=(3,100), b=(4,4) yields
/// 4, and 4 < 3|4=7 — caught by the soundness harness, issue #116.)
pub fn rng_or(a: Range, b: Range) -> Range {
    let t = range_tnum(a).or(range_tnum(b));
    let (t_lo, t_hi) = tnum_interval(t);
    (a.0.max(b.0).max(t_lo), t_hi)
}

/// Bitwise XOR with tnum-derived bit constraints (kernel `tnum_xor`
/// and `reg_bounds_sync`): the result's known bits bound both ends of
/// the interval instead of the full range.
pub fn rng_xor(a: Range, b: Range) -> Range {
    let t = range_tnum(a).xor(range_tnum(b));
    tnum_interval(t)
}

/// Constant shift left: a range wrapping across a block boundary loses
/// its single-interval shape.
pub(crate) fn rng_lsh(a: Range, k: u32) -> Range {
    if k == 0 {
        return a;
    }
    if k >= 64 {
        return (0, 0);
    }
    // x << k is monotone within a block of size 2^(64-k); a range
    // spanning two blocks wraps multiple times
    if (a.0 >> (64 - k)) == (a.1 >> (64 - k)) {
        (a.0 << k, a.1 << k)
    } else {
        (0, u64::MAX)
    }
}

/// Constant logical shift right — monotone.
pub(crate) fn rng_rsh(a: Range, k: u32) -> Range {
    if k >= 64 {
        return (0, 0);
    }
    (a.0 >> k, a.1 >> k)
}

/// Constant arithmetic shift right — monotone on the signed view.
pub(crate) fn rng_arsh(a: Range, k: u32) -> Range {
    if k >= 64 {
        if (a.0 as i64) < 0 {
            return (u64::MAX, u64::MAX);
        }
        return (0, 0);
    }
    let lo = (a.0 as i64) >> k;
    let hi = (a.1 as i64) >> k;
    (lo as u64, hi as u64)
}

/// Multiplication: exact for constants, the full range otherwise
/// (sound; the corpus never multiplies non-constants).
pub fn rng_mul(a: Range, b: Range) -> Range {
    if a.0 == a.1 && b.0 == b.1 {
        let v = a.0.wrapping_mul(b.0);
        (v, v)
    } else {
        (0, u64::MAX)
    }
}

/// Truncate to 32 bits and zero-extend: the image of `[lo,hi]` under
/// `x ↦ x & 0xffff_ffff`, as a single 32-bit interval when it is one.
pub(crate) fn truncate32(x: u64) -> u64 {
    x & 0xFFFF_FFFF
}

pub(crate) fn range32(a: Range) -> Range {
    if a.0 >> 32 == a.1 >> 32 {
        (truncate32(a.0), truncate32(a.1))
    } else {
        (0, u32::MAX as u64)
    }
}

/// Interpret `[lo,hi]` as a signed i64 interval, when it is one
/// (`None` when the range straddles the sign bit).
pub(crate) fn as_signed(a: Range) -> Option<(i64, i64)> {
    // a single signed interval exists iff the range does not straddle
    // the sign bit
    if a.1 < (1 << 63) || a.0 >= (1 << 63) {
        Some((a.0 as i64, a.1 as i64))
    } else {
        None
    }
}

// ── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    type BitwiseOp = fn(u64, u64) -> u64;
    type BitwiseCheck = (Range, Range, BitwiseOp);

    #[test]
    fn range_add_exact() {
        assert_eq!(rng_add((1, 3), (5, 7)), (6, 10));
        // x ∈ [MAX-2, MAX], y ∈ {0, 1}: the image wraps around 0 and
        // is NOT a single interval → full range
        assert_eq!(rng_add((u64::MAX - 2, u64::MAX), (0, 1)), (0, u64::MAX));
        assert_eq!(
            rng_add((u64::MAX - 2, u64::MAX), (0, 0)),
            (u64::MAX - 2, u64::MAX)
        );
        // a span crossing a 2^64 boundary cannot be one interval
        assert_eq!(rng_add((0, u64::MAX), (0, 1)), (0, u64::MAX));
    }

    #[test]
    fn range_sub_exact() {
        assert_eq!(rng_sub((10, 20), (1, 5)), (5, 19));
        // x ∈ [0,5], y ∈ [10,12]: x-y ∈ [-12,-5] → [MAX-11, MAX-4]
        assert_eq!(rng_sub((0, 5), (10, 12)), (u64::MAX - 11, u64::MAX - 4));
        assert_eq!(rng_sub((0, u64::MAX), (0, u64::MAX)), (0, u64::MAX));
    }

    #[test]
    fn range_bitwise() {
        assert_eq!(rng_and((0, 255), (0, 15)), (0, 15));
        // x|y >= max(x,y), lifted by the tnum known-one bits, and the
        // upper bound is the tnum possible-one mask rather than MAX
        assert_eq!(rng_or((8, 8), (1, 2)), (8, 11));
        assert_eq!(rng_xor((0, 1), (0, 1)), (0, 1));
        // tnum known-one/known-zero bits tighten both ends
        assert_eq!(rng_and((0x10, 0x1f), (0x10, 0x1f)), (0x10, 0x1f));
        assert_eq!(rng_and((0x10, 0x1f), (0x20, 0x2f)), (0, 0x0f));
        assert_eq!(rng_or((0x18, 0x18), (4, 7)), (0x1c, 0x1f));
        assert_eq!(rng_or((0x3d, 0x3e), (0x0c, 0x38)), (0x3d, 0x3f));
        assert_eq!(rng_xor((0x30, 0x3f), (0x31, 0x34)), (0, 0x0f));
        // constants stay exact
        assert_eq!(rng_and((12, 12), (10, 10)), (8, 8));
        assert_eq!(rng_or((61, 61), (40, 40)), (61, 61));
        assert_eq!(rng_xor((61, 61), (40, 40)), (21, 21));
    }

    /// Every concrete `x op y` for all members of all 4-bit interval
    /// pairs must lie in the computed interval, and the interval must
    /// be at least as tight as the interval-only legacy bounds.
    #[test]
    fn range_bitwise_exhaustive_4bit() {
        let max = 0xfu64;
        for a0 in 0..=max {
            for a1 in a0..=max {
                for b0 in 0..=max {
                    for b1 in b0..=max {
                        let a = (a0, a1);
                        let b = (b0, b1);
                        let legacy_and = (0, a1.min(b1));
                        let legacy_or = (a0.max(b0), u64::MAX);
                        let legacy_xor = (0, u64::MAX);
                        let checks: [BitwiseCheck; 3] = [
                            (rng_and(a, b), legacy_and, |x, y| x & y),
                            (rng_or(a, b), legacy_or, |x, y| x | y),
                            (rng_xor(a, b), legacy_xor, |x, y| x ^ y),
                        ];
                        for (r, old, op) in checks {
                            assert!(r.0 <= r.1, "inverted interval {r:?}");
                            assert!(r.0 >= old.0 && r.1 <= old.1, "wider than legacy {r:?}");
                            for x in a0..=a1 {
                                for y in b0..=b1 {
                                    let v = op(x, y);
                                    assert!(r.0 <= v && v <= r.1, "x={x} y={y} v={v} r={r:?}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Every ranked precision witness from issue #117 now gets a
    /// strictly tighter interval from the tnum-augmented operators,
    /// and the concrete member stays contained.
    #[test]
    fn range_bitwise_tightens_ranked_witnesses() {
        let ranked = include_str!("../../tests/data/witnesses/ranked.txt");
        let parse = |line: &str, marker: &str| -> (u64, u64) {
            let field = line
                .split(marker)
                .nth(1)
                .unwrap_or_else(|| panic!("{marker} missing: {line}"))
                .split(')')
                .next()
                .expect("pair");
            let (lo, hi) = field.split_once(',').expect("pair");
            let hex =
                |s: &str| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).expect("hex");
            (hex(lo), hex(hi))
        };
        let mut checked = 0usize;
        for line in ranked.lines() {
            if line.starts_with("precision-witness") {
                continue;
            }
            let a = parse(line, "a=(");
            let b = parse(line, "b=(");
            let concrete = parse(line, "concrete=(");
            let (r, old, op): BitwiseCheck = if line.contains(" or [") {
                (rng_or(a, b), (a.0.max(b.0), u64::MAX), |x, y| x | y)
            } else if line.contains(" xor [") {
                (rng_xor(a, b), (0, u64::MAX), |x, y| x ^ y)
            } else if line.contains(" and [") {
                (rng_and(a, b), (0, a.1.min(b.1)), |x, y| x & y)
            } else {
                continue;
            };
            assert!(r.0 >= old.0 && r.1 <= old.1, "outside legacy {r:?} {old:?}");
            assert!(r.1 - r.0 < old.1 - old.0, "not tighter: {line} new={r:?}");
            let v = op(concrete.0, concrete.1);
            assert!(r.0 <= v && v <= r.1, "concrete outside {r:?}: {line}");
            checked += 1;
        }
        assert_eq!(checked, 20, "ranked witnesses checked");
    }

    #[test]
    fn range_shifts() {
        assert_eq!(rng_lsh((1, 3), 2), (4, 12));
        // x ∈ [2^63+1, 2^64-1], x<<1 wraps to [2, 2^64-2] (evens) —
        // a single (over-approx) interval in the same 2^64 block
        assert_eq!(
            rng_lsh((0x8000_0000_0000_0001, 0xFFFF_FFFF_FFFF_FFFF), 1),
            (2, u64::MAX - 1)
        );
        assert_eq!(rng_rsh((16, 48), 3), (2, 6));
        // arithmetic shift: [-8,-1] >> 3 = -1/-1 (sign fill)
        assert_eq!(rng_arsh((u64::MAX - 7, u64::MAX), 3), (u64::MAX, u64::MAX));
        assert_eq!(rng_arsh((0x100, 0x1FF), 3), (0x20, 0x3F));
        // a shift >= 64 saturates by sign
        assert_eq!(rng_arsh((u64::MAX, u64::MAX), 64), (u64::MAX, u64::MAX));
        assert_eq!(rng_arsh((1, 1), 64), (0, 0));
    }

    #[test]
    fn truncation() {
        assert_eq!(range32((0x1_0000_0001, 0x1_0000_0003)), (1, 3));
        assert_eq!(range32((0, 0xFFFF_FFFF_FFFF_FFFF)), (0, u32::MAX as u64));
    }
}
