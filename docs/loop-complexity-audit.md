# Loop-complexity audit: `seed-20261013-2` and SCEV/widening parity (#170)

## Classification

`seed-20261013-2` is a **kernel-side false reject caused by strict-mode
speculative-path exploration exhausting the kernel verifier's
processed-instruction budget**, not a model gap or a soundness bug.

- The program is the generated `BoundedLoop` idiom: a 29-iteration
  counter loop. mini, concrete, and the independent spec all accept it.
- The same kernel accepts it when the loader is privileged
  (`bypass_spec_v1` on). Only the strict guest mode used by the audit
  campaign (CAP_BPF + CAP_NET_ADMIN, without CAP_PERFMON) rejects it.
- Under strict mode the kernel explores a statically-decided-dead branch
  of the loop's final comparison speculatively. The speculative path
  re-enters the loop with both registers unknown and walks an ascending
  `umin` chain until `env->insn_processed` crosses
  `BPF_COMPLEXITY_LIMIT_INSNS` (1,000,000), producing
  `BPF program is too large. Processed 1000001 insn`.

**No whitelist fingerprint is added.** This is the same live false-reject
mechanism as K-1b in `tools/WHITELIST.md`: a predicate covering
"mini ACCEPT + strict kernel Complexity reject" would suppress K-1b too
(`r0=0; r0+=1; if r0!=4 goto -2; exit` produces the same 1M-insn reject
on the recorded kernel). The existing `fuzz::oracle` policy
(`strict_speculative_loop_is_precision_candidate`, introduced in
`4eb4613`) deliberately keeps strict speculative-loop rejections as
precision/kernel-overstrict candidates. The regression test
`tests/loop_complexity.rs` pins that classification and the non-whitelist
decision instead of hiding it.

A model-side "budget check" is also not appropriate: it would make mini
reject safe bounded loops that the privileged kernel accepts, replacing
a kernel false reject with a model over-reject. The existing
`mini-complexity-budget` fingerprint already covers the reverse direction
(mini's 256-iteration budget vs the kernel's larger limits).

## Recorded finding and reduced reproducer

Artifact directory:
`fuzz-out/qemu-audit-smoke/findings/kernel-overstrict-candidate-seed-20261013-2/`

| field | value |
|---|---|
| label | `kernel-overstrict-candidate` |
| name | `seed-20261013-2` |
| mini / spec | ACCEPT / ACCEPT |
| kernel | REJECT (`BPF program is too large. Processed 1000001 insn`, category `Complexity`) |
| kernel image | bpf-next `7.2.0-rc6-gf79066c78402` |

Reduced program (`tests/data/loop-complexity/seed-20261013-2.bin`,
56 bytes):

```text
0: r0 = 0
1: r5 = 29
2: r9 = 0
3: r9 += 1
4: if r9 < r5 goto -2          // unsigned JLT, target pc 3
5: r0 = r9
6: exit
```

Byte encoding:
`b700000000000000 b70500001d000000 b709000000000000 0709000001000000 ad59feff00000000 bf90000000000000 9500000000000000`

The program is already a minimal 7-instruction single-loop idiom: it was
generated directly as the bounded-loop idiom (seed 20261013 iteration 2),
so no separate ddmin reduction was required; the reproduction is the
focused QEMU replay above plus `cargo test --test loop_complexity` for
the model side and expected classification.

## Kernel-side reproduction

The recorded `bzImage` (`fuzz-out/qemu-assets/bzImage`, 7.2.0-rc6) was
booted on a local QEMU guest over a 9p share and the 56-byte program was
submitted to `/sbin/agent`:

| guest mode | kernel verdict |
|---|---|
| strict (`--strict`, CAP_BPF only) | `REJECT BPF program is too large. Processed 1000001 insn errno=0` |
| privileged (no strict marker) | `ACCEPT` |

The same result was reproduced on a bpf-next 7.3 guest
(`a30c772627b2`, which includes the SCEV/widening series): strict ->
same 1,000,001-insn `Complexity` reject; privileged -> `ACCEPT`.
On that 7.3 guest the privileged kernel also accepted 300- and
1000-iteration bounded loops and 32-bit counter loops, which exercises
the new SCEV widening paths.

### Exact mechanism (recorded 7.2.0-rc6 and current bpf-next)

1. `CapMode::CapBpf` keeps CAP_BPF and CAP_NET_ADMIN but drops
   CAP_PERFMON (`src/krun.rs`). In the kernel:
   `env->bypass_spec_v1 = bpf_bypass_spec_v1(token)`
   (`include/linux/bpf.h`: `bpf_jit_bypass_spec_v1() ||
   cpu_mitigations_off() || bpf_token_capable(token, CAP_PERFMON)`),
   so strict loads have `bypass_spec_v1 == false`.
2. In `check_cond_jmp_op` (kernel/bpf/verifier.c), a statically decided
   branch (`pred == 0` or `pred == 1`) pushes the other direction for
   speculative execution simulation via `sanitize_speculative_path()`
   when `!env->bypass_spec_v1`.
3. `sanitize_speculative_path()` pushes a state with
   `speculative=true` and, for `BPF_X` comparisons, calls
   `mark_reg_unknown()` on both dst and src. At the final iteration of
   `seed-20261013-2`, `r9 == r5 == 29`, so the `JLT` falls through; the
   pushed speculative branch re-enters the loop head at pc 3 with `r9`
   and `r5` unknown.
4. The speculative loop then executes `r9 += 1` and forks the unknown
   `r9 < r5` comparison. Each taken speculative iteration refines
   `r5.umin` upward and increments `r9`, so the state arriving at pc 3
   changes every iteration. `bpf_is_state_visited()` never finds a
   matching completed state to prune against.
5. The verifier runs until `env->insn_processed > BPF_COMPLEXITY_LIMIT_INSNS`
   (`include/linux/bpf.h`: `BPF_COMPLEXITY_LIMIT_INSNS = 1000000`),
   returning `-E2BIG` with
   `BPF program is too large. Processed 1000001 insn`.

Evidence from the guest full log (7.2.0-rc6, `AGENT_LOG=2`):

```text
from 4 to 3 (speculative execution): R5=scalar(umin=0x3c7ea) R9=scalar(umin=0x3c7ea,umax=0xfffffffffffffffe) R10=fp0
3: (07) r9 += 1                       ; R9=scalar(umin=0x3c7eb)
4: (ad) if r9 < r5 goto pc-2          ; R5=scalar(umin=0x3c7eb) R9=scalar(umin=0x3c7eb)
...
BPF program is too large. Processed 1000001 insn
processed 1000001 insns (limit 1000000) max_states_per_insn 4 total_states 25001 peak_states 25001 mark_read 0
```

The same mechanism appears with an immediate-bound 32-bit loop
(`r9 += 1; if r9 < 29 goto -2`): its speculative state repeats exactly
after widening and `is_state_visited()` rejects it sooner with
`infinite loop detected at insn 2` (category `Loop`, 219 processed
insns). Both messages are side effects of speculative-path exploration
on a statically-dead branch, not semantic rejections; the real paths
terminate and privileged loading accepts both programs.

## Whitelist decision

`tools/WHITELIST.md` requires every entry to name the exact mechanism and
forbids broad rules that hide live false rejects. The K-1b program
(`r0=0; r0+=1; if r0!=4 goto -2; exit`) is rejected by the same recorded
kernel under strict mode with the same
`BPF program is too large. Processed 1000001 insn` message (privileged
accepts it). Therefore:

- no `strict-speculative-loop-budget` fingerprint is added;
- `tools/WHITELIST.md` records the non-entry explicitly;
- `src/fuzz/oracle.rs` keeps the strict speculative-loop rejection in the
  precision/kernel-overstrict candidate path, with a regression test for
  both the `Loop` and `Complexity` manifestations;
- `tests/loop_complexity.rs` checks the reduced fixture's mini/spec
  acceptance, strict-kernel classification, and that `whitelisted()`
  returns `None` for the pair.

## 32-bit linear SCEV / bounded-loop widening parity status

### Kernel status

- The recorded campaign kernel (`7.2.0-rc6-gf79066c78402`, 2026-08-17)
  predates the bpf-next SCEV series: it has no `scev.c`, no linear
  scalar-evolution expressions, and no SCEV widening. It accepts the
  29-iteration loop by ordinary bounded-loop state exploration when
  privileged, and rejects it under strict speculative hardening (above).
- Upstream bpf-next 7.3 (`a30c772627b2`, 2026-10-28) has
  `kernel/bpf/scev.c` with the series merged as `60e1e9f03ba7`:
  `1501b536818b` computes scalar evolution expressions for loops,
  `6ccf49f79327` uses SCEV to widen bounded loops, and `32e962577d2d`
  adds 32-bit linear scalar evolution (merged by `60e1e9f03ba7`), with
  follow-ups in `9ce722236a20` (`zext32` simplification, pointer-operand
  rejection, clamp/iteration-count fixes). On the QEMU guest for that
  kernel, privileged loads accept the 300- and 1000-iteration loops and
  32-bit counter loops, confirming the widening paths are active.
- Current bpf-next `/tmp/bpfnext-latest` (7.4.0-rc7, `6eb627e`) no longer
  contains `kernel/bpf/scev.c`. Its loop widening lives in the
  equation/flow/join architecture:
  `kernel/bpf/equation.c`, `equation_join.c`
  (`match_iv`, `compute_trip_count`, `new_phi`, `widen_low32`,
  `bpf_guess_trip_threshold`), `kernel/bpf/flow.c` (trip/leftover
  handling, `bpf_guess_first_trips`), `kernel/bpf/join.c`, and
  `kernel/bpf/verifier.c::scalar_widen`. `widen_low32` and the `jmp32`
  flags in `match_iv`/`compute_trip_count` carry the 32-bit widening
  capability forward. The budget was also reworked: `BPF_MAX_COST`
  (`1ULL << 33`, `BPF_COST_INSN = 128`, `BPF_LIMITS_SHIFT_UNPRIV = 5`;
  `include/linux/bpf_verifier.h`) is enforced in
  `kernel/bpf/flow.c::bpf_check_limits` ("BPF program is too complex:
  cost ... memory ..."), while `BPF_COMPLEXITY_LIMIT_INSNS` is now the
  program-size cap. Strict speculation still calls
  `sanitize_speculative_path` whenever `!bypass_spec_v1`.

### Model status

| component | loop model | parity gap |
|---|---|---|
| mini (`src/mini.rs`) | explicit abstract-state exploration with kernel-style checkpoints/pruning and infinite-loop detection; budgets `max_states 1024`, `max_steps 100_000`, `max_loop_iterations 256` | no SCEV expression/LINEAR_SCEV, no recurrence threshold widening, no kernel cost/processed-insn budget; loops above 256 iterations reject (`back-edge exceeds max loops`), even when the SCEV/widening kernel accepts them (`mini-complexity-budget`) |
| spec (`src/spec/runner.rs`) | single wrapping u64 intervals + visited-set convergence; budgets `max_states 8192`, `max_steps 200_000` | also no SCEV/widening; accepts the 29- and 300-iteration fixtures by explicit exploration |
| mini 32-bit ALU/JMP32 | `Mov32Imm` produces range `[0, imm]` (not an exact constant) in `src/exec.rs`; `jmp32_verdict` only decides constant/constant comparisons and `Jmp32` successors perform no range refinement | `w5=29; w9=0; w9+=1; jne32 w9,w5,-2` does not converge in mini (hits the 256 loop-head budget), although spec and privileged kernel accept it; 32-bit immediate loops (`jne32 w9,29`) converge by exact iteration |
| strict speculative-path axis | mini/spec model privileged semantics; no `bypass_spec_v1` / sanitized dead-branch exploration | strict kernel rejects bounded loops via `Loop` or `Complexity` as a kernel-side false reject; kept as a finding by policy, explained in this document |

### Follow-up parity work

1. Add 32-bit SCEV/widening parity to mini (or an explicit linear-recurrence
   summary plus threshold widening) so bounded loops above
   `max_loop_iterations` do not fall into `mini-complexity-budget`.
2. Fix mini's 32-bit precision prerequisites: fold `Mov32Imm` to an exact
   zero-extended constant, and refine `Jmp32` branches on 32-bit ranges so
   32-bit register-bound loops converge before adding SCEV.
3. If kernel budget parity is desired, model the kernel's cost/memory
   budget rather than a fixed loop-iteration count, and keep it separate
   from the privileged/strict capability axis.
4. Keep strict-mode speculative-path false rejects explained by this
   audit and covered by tests; do not add a whitelist fingerprint that
   would also suppress K-1b.
