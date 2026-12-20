# Selftest corpus replay (#139)

`replay` compares the kernel's own verifier selftests against the three
rand-verifier axes. It is the cheapest source of signal we have: the 479
labelled programs extracted by `tools/selftest_corpus.py` expose model gaps
in about a minute, where a kernel-backed fuzz campaign needs hours to find
its first new program shape.

## Corpus

```
python3 tools/selftest_corpus.py --tree <bpf-next> --out /tmp/selftest-corpus --check-lock
```

The extractor is pinned by `tools/selftest-corpus.lock` (kernel commit,
fragment/program counts, catalog hash). The current kernel pin lives in
`tools/kernel-baseline.env`; `tools/check-kernel-baseline.sh` verifies that
the lock, CI fetch commit and documentation agree with it. CI refreshes the
lock only when the kernel selftests are intentionally re-pinned.

## Running a replay

```sh
cargo run --release --bin replay -- \
    --manifest /tmp/selftest-corpus/manifest.jsonl \
    --programs /tmp/selftest-corpus/programs \
    --json /tmp/replay.json
```

Columns:

| column | meaning |
|---|---|
| `expected` | the selftest's `.result` / `.result_unpriv` expectation |
| `kernel` | the expectation, or a recorded kernel column (`--kernel-column`) |
| `mini` | rand-verifier's abstract verifier |
| `spec` | the independent safety spec (`ACCEPT` / `REJECT` / `INCONCLUSIVE`) |
| `finding` | the campaign classification (`oracle::classify_env_with_gap`) |
| `surface_gap` | the model-unsupported category when `finding == "surface-gap"` (`decode-unsupported`, `unknown-map-fd`, `unknown-helper`, `unknown-kfunc`, `unmodeled-ctx`, `unmodeled-prog-type`, `other`) |

Raw agreement is reported separately from the classification: `agree-*`,
`rv-overstrict` (mini rejects, kernel accepts) and `rv-unsound` (mini
accepts, kernel rejects). Classification counts follow the oracle
precedence, so a case can be `inconclusive` (concrete budget) while still
counting as `agree-reject` on the raw axis.

## Kernel column

CI has no bpf-next image, so the hosted gate uses the selftest expectations
and a committed baseline. To record the real kernel column on the pinned
image (the assets dir holds the guest `bzImage` and `rootfs.cpio.gz`):

```sh
# one-time: populate the assets dir with the pinned bzImage and rootfs
# Historical asset path from the bpf-next a30c772627b2 measurement.
export QEMU_ASSETS=$PWD/fuzz-out/kernel-a30c772627b2
tools/qemu-share.sh --fresh
tools/qemu-boot.sh
python3 tools/guest_replay.py \
    --share "$QEMU_ASSETS/share" \
    --manifest /tmp/selftest-corpus/manifest.jsonl \
    --programs /tmp/selftest-corpus/programs \
    --out /tmp/kernel-column.jsonl
tools/qemu-boot.sh --stop
cargo run --release --bin replay -- \
    --manifest /tmp/selftest-corpus/manifest.jsonl \
    --programs /tmp/selftest-corpus/programs \
    --kernel-column /tmp/kernel-column.jsonl \
    --json /tmp/replay.json
```

`guest_replay.py` writes one JSONL row per kernel verdict with `id`,
`verdict`, `message` and `insn_idx` (the fields `replay --kernel-column`
consumes), plus kernel provenance fields `kernel_commit`, `kernel_version`
and `kernel_release`. The guest records `/proc/version` during the batch;
pass `--kernel-commit <sha>` to pin an explicit commit. Non-verdict
infrastructure failures (timeout, cannot-read, unprivileged denial) are
counted and skipped, never written as fake verdicts. The rows carry that
provenance, so commit the column together with the report (`--json`) and
a later review can tell which kernel produced it.

## Baseline gate

`tools/replay-baseline.json` lists the findings that are already known and
triaged. CI runs:

```sh
cargo run --release --bin replay -- \
    --manifest /tmp/selftest-corpus/manifest.jsonl \
    --programs /tmp/selftest-corpus/programs \
    --baseline tools/replay-baseline.json --gate
```

The gate fails when a finding id is **not** in the baseline. Shrinking the
list (a model learns a surface) is always allowed: regenerate the baseline

```sh
cargo run --release --bin replay -- \
    --manifest /tmp/selftest-corpus/manifest.jsonl \
    --programs /tmp/selftest-corpus/programs \
    --baseline tools/replay-baseline.json --write-baseline
```

and commit the smaller list. Never add an id without a triage note in the
issue that owns the gap.

## Current baseline (bpf-next `7.4.0-rc7`, `6eb627effe3d`)

The current pinned baseline is `tools/kernel-baseline.env`: bpf-next
commit `6eb627effe3d01088c29ad34b9d9434141efd8a3`, Linux `7.4.0-rc7`
(label `bpf-next-7.4.0-rc7`). The corpus lock, CI fetch commit, replay
baseline and these references were refreshed from that tree.

**Baseline: 14 allowed findings, 227 surface gaps (479 corpus cases).**
Classification counts in the regenerated `tools/replay-baseline.json`:
`agree` 165, `whitelisted` 43, `inconclusive` 30,
`kernel-overstrict-candidate` 1, `kernel-unsound-candidate` 8,
`soundness-candidate` 3, `rv-precision-gap` 1, `rv-soundness-bug` 1,
`surface-gap` 227.

The 14 allowed findings are known model gaps, not new kernel behaviour:

| cases | disagreement | follow-up |
|---|---|---|
| `calls__058/059/062/063/069/071` | spec rejects (stack read / R0 at exit) on programs the kernel accepts after BPF-to-BPF calls | spec call-frame model |
| `calls__031` | mini reports an infinite loop on a bounded BPF-to-BPF call program the kernel accepts | call/loop exploration |
| `calls__067` | mini rejects a 16-frame call chain as too deep; kernel accepts | call-depth budget |
| `precise__000/001` | `ptr -= ptr` on map values: kernel accepts, mini/spec reject | pointer-difference arithmetic |
| `ctx_skb__004` | the same insn sees two pointer types across loop iterations; the kernel rejects ("same insn cannot be used with different pointers"), mini accepts | state-pruning pointer identity |
| `jset__006/007` | the spec has no tnum/bit refinement for JSET, so it explores a branch the kernel prunes | spec bit-level refinement |
| `atomic_fetch__000` | an atomic fetch on a spilled map pointer: the concrete coverage check sees the pointer in the fetch result while the abstract side keeps a widened value | concrete atomic coverage |

Recent closures:

- `dead_code__005` — `check_cfg` accepts a trailing `JMP` like the kernel.
- Atomics (`STX|ATOMIC` W/DW: add/or/and/xor/xchg/cmpxchg, fetch
  forms) are decoded and modelled: the old value goes to src_reg for
  fetch and R0 for cmpxchg (kernel `bpf_atomic_load_reg`), stack targets
  go through the read path (initialization, spill size), the operand
  must be a scalar, and the memory becomes unknown.
- MOV32, JMP32, JSET and the legacy packet loads (`LD_ABS`/`LD_IND`,
  #136) are decoded and modelled: constant-only branches are decided
  statically, `jset imm` clears the tested bits on the fall-through, and
  the packet loads mirror `check_ld_abs` (R6 must be the context, R1-R5
  are caller-saved).
- `jump__000..004` — privileged pointer comparisons (`allow_ptr_leaks`):
  mini keeps both branches, the concrete side compares model addresses,
  the spec pushes both successors, and a spill of an uninitialized
  register marks the slot uninitialized instead of aborting the run. The
  unprivileged half of the rule (`"R%d pointer comparison prohibited"`)
  is the second axis in `tools/MODES.md`.
- Common base-helper contracts (#171): `map_delete_elem` (3),
  `get_current_pid_tgid` (14), `get_current_uid_gid` (15),
  `get_numa_node_id` (42, corrected from the old wrong id 10),
  `get_current_cgroup_id` (80), `jiffies64` (118), and
  `get_current_ancestor_cgroup_id` (123) are modeled in both the mini
  and spec tables. Helpers without a program-type-independent contract
  (e.g. `get_cgroup_classid` 17, `skb_vlan_push` 18,
  `perf_event_output` 25, `kptr_xchg` 194) stay `unknown-helper` surface
  gaps.

399 of 479 cases have a modelled prog type; the other 80 are
`unmodeled-prog-type` surface gaps. Surface gaps (227 total: 80 prog
types + 147 decode/load surfaces) are counted separately and never gate
the replay.

The drift baseline `tools/drift-baseline/v0.9-bpfnext-7.2.0-rc6.json` is
kept as a **historical** measurement on bpf-next `7.2.0-rc6`; it is not
relabelled when the pinned baseline moves.

## Refreshing the pinned baseline

1. Put the new commit, Linux version and label in
   `tools/kernel-baseline.env` (`KERNEL_COMMIT`, `KERNEL_VERSION`,
   `KERNEL_LABEL`).
2. Sparse-checkout the pinned tree (`tools/include`, `tools/lib`,
   `tools/testing/selftests/bpf/verifier`), then rewrite the corpus
   lock from the extraction and verify it:

   ```sh
   python3 tools/selftest_corpus.py --tree <bpf-next> --out /tmp/selftest-corpus \
       --write-lock tools/selftest-corpus.lock --commit <new-sha>
   python3 tools/selftest_corpus.py --tree <bpf-next> --out /tmp/selftest-corpus \
       --check-lock
   ```

3. Rebuild and regenerate the replay baseline for the new corpus in the
   same expectation mode (`kernel_source: expected`), then run the gate:

   ```sh
   cargo build --release --bin replay
   ./target/release/replay \
       --manifest /tmp/selftest-corpus/manifest.jsonl \
       --programs /tmp/selftest-corpus/programs \
       --baseline tools/replay-baseline.json --write-baseline
   ./target/release/replay \
       --manifest /tmp/selftest-corpus/manifest.jsonl \
       --programs /tmp/selftest-corpus/programs \
       --baseline tools/replay-baseline.json --gate
   ```

4. Update the corpus job's `git fetch ... origin <sha>` in
   `.github/workflows/ci.yml` to the new `KERNEL_COMMIT`.
5. Update the current-baseline counts and short-commit references in
   `tools/SELFTEST_REPLAY.md` and the tooling docs; label older
   measurement/evidence references **historical** instead of relabelling
   them (the historical drift baseline keeps its `7.2.0-rc6` provenance).
6. Verify everything and optionally warn about upstream drift:

   ```sh
   ./tools/check-kernel-baseline.sh
   ./tools/check-kernel-baseline.sh --remote
   ```

## Surface-gap breakdown workflow

The classification counts in `tools/replay-baseline.json` only carry the
total surface-gap count; the per-category breakdown lives in the replay
report (`cases[].surface_gap` and `summary.surface_gaps`). Run the pinned
corpus replay and summarize the report by category:

```sh
cargo run --release --bin replay -- \
    --manifest /tmp/selftest-corpus/manifest.jsonl \
    --programs /tmp/selftest-corpus/programs \
    --json /tmp/replay-report.json
python3 tools/surface-gaps.py --report /tmp/replay-report.json \
    --baseline tools/replay-baseline.json
```

The script also accepts `--kind <category>` to list every matching case id,
file, and model reason (for example `--kind unknown-helper`), which is the
input for picking the next contract to model. Older reports created before
#171 lack the per-case category and are reported as `unclassified` rather
than silently folded into `other`.

For reference, the replay run on the current bpf-next extraction used
during #171 (kernel `6eb627eff`, 479 programs) after the helper contracts
landed breaks down as follows — regenerate the pinned report with the
commands above rather than committing these as the baseline:

| surface-gap kind | count |
|---|---:|
| `unmodeled-prog-type` | 80 |
| `other` | 73 |
| `unmodeled-ctx` | 31 |
| `unknown-helper` | 16 |
| `unknown-kfunc` | 14 |
| `decode-unsupported` | 11 |
| **total** | **225** |

Remaining priorities, largest and most reusable first:

1. `unmodeled-prog-type` (80): program types without a context model.
2. `other` (73): unmodeled memory/pointer-kind checks (e.g. map-value
   pointer loads/stores, non-stack pointer bases); `--kind other` lists
   the affected cases.
3. `unmodeled-ctx` (31): packet-pointer context fields
   (`data`/`data_end`/`data_meta`/`sk`) for sched_cls/sched_act and XDP.
4. `unknown-helper` (16): the remaining helpers whose contracts are not
   safe to model yet (`get_cgroup_classid` 17 is program-type-dependent,
   `skb_vlan_push` 18 and `perf_event_output` 25 take context/map args,
   `kptr_xchg` 194 returns a referenced BTF pointer, and the invalid id
   1234567 should follow the kernel's `invalid func unknown#N`
   rejection instead of being a surface gap).
5. `unknown-kfunc` (14): kfunc BTF resolution/argument validation.
6. `decode-unsupported` (11): remaining decode/model gaps such as
   `ldimm64` pseudo classes.

Surface gaps are counted separately and never gate the replay.
