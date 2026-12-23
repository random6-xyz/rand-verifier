// ── Gap-preserving instruction reduction ────────────────────────────────────

use crate::fuzz::reduce::ddmin::{OracleCache, ddmin};
use crate::insn::decode_program;

use super::input::{SearchConfig, search_runtime};
use super::{GapClass, RuntimeConfig};

/// Reduce a raw program while preserving "a runtime violation of the same
/// class is still found". Uses the existing ddmin + branch-offset fixup
/// (`delete_insns`); deletions that break jumps are rejected by the fixup.
///
/// Returns the reduced raw bytecode, or `None` when the baseline does not
/// exhibit the target class (defensive) or the program cannot be decoded.
pub fn reduce_runtime_gap(
    bytes: &[u8],
    cfg: &RuntimeConfig,
    search: &SearchConfig,
    target: GapClass,
    budget: usize,
) -> Option<Vec<u8>> {
    let mut oracle = |candidate: &[u8]| -> bool {
        let Ok(insns) = decode_program(candidate) else {
            return false;
        };
        let result = search_runtime(&insns, cfg, search);
        matches!(result.violation(), Some(v) if v.class == target)
    };
    let mut cache = OracleCache::new(budget);
    ddmin(bytes, &mut cache, &mut oracle)
}
