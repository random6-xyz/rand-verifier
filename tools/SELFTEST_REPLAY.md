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

The optional `nr_cpu_ids` field records the guest CPU count (#203): the
kernel bounds `bpf_get_smp_processor_id` (helper 8) to
`[0, nr_cpu_ids - 1]`, so the same program is kernel-REJECT on a 2-CPU
guest and kernel-ACCEPT on a 1-CPU guest. The guest run script writes
`grep -c ^processor /proc/cpuinfo` into `<share>/guest-nr-cpus`;
`--nr-cpus <n>` overrides it (then `RV_NR_CPU_IDS`). When present the
field must be a positive integer (or `null`) and agree across rows, and
`replay --kernel-column` uses it as the modeled `nr_cpu_ids` unless
`--nr-cpu-ids` / `RV_NR_CPU_IDS` pins one. The model default is 1 (the
campaign/kernel-column guest `smp=1`), and every model config
(`VerifierLimits`, `ConcreteLimits`, `SpecLimits`, `RuntimeConfig`)
carries the same `nr_cpu_ids` parameter.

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

## Kernel-column provenance contract (#175)

A recorded kernel column is a JSONL artifact consumed by
`replay --kernel-column`. Rows come from `tools/guest_replay.py` (#168)
and carry kernel provenance; the validator (`tools/validate_kernel_column.py`,
Python standard library only) gates the artifact before `replay` reads it:

```sh
python3 tools/validate_kernel_column.py /tmp/kernel-column.jsonl \
    --expected-kernel-commit <pinned-commit> \
    --expected-kernel-version <kernel-version>
```

Schema and validation rules:

- UTF-8 JSONL, one JSON object per non-empty line; malformed JSON (including
  duplicate keys or non-standard `NaN`/`Infinity` constants), non-object
  rows, and invalid UTF-8 are rejected with `file:line` errors.
- `id`: required unique non-empty string (duplicate ids are rejected).
- `verdict`: required, exactly `ACCEPT` or `REJECT` (infrastructure failures
  and skipped results are not verdicts and must never be written as rows).
- `message`: optional (or `null`) string; `insn_idx`: optional non-negative
  integer. Extra producer fields such as `errno`, `prog_type`, `caps` and
  `use_unpriv` are allowed. `nr_cpu_ids` is an optional positive integer
  (or `null`); when present it must agree across rows.
- Provenance is required on **every** row: `kernel_commit` (7-40
  hexadecimal characters from the pinned kernel SHA), `kernel_version`
  (non-empty, from `/proc/version` or an explicit version pin) and
  `kernel_release` (non-empty, `uname -r`). Missing, empty, wrongly typed
  or malformed provenance is rejected, and rows whose provenance differs
  from the rest of the column are rejected (a column is one kernel's
  verdicts).
- `--expected-kernel-commit` pins the commit (an abbreviated prefix and
  the full SHA match); `--expected-kernel-version` matches the recorded
  `kernel_version`, the release token extracted from a full
  `Linux version <release> ...` string, or `kernel_release`.
- Exit status is 0 for a valid column, 1 for validation errors (all errors
  are reported with `file:line` to stderr), and 2 for CLI or I/O errors.

`replay --kernel-column` applies the same contract when it reads the
column: missing/malformed provenance, invalid verdicts, duplicate ids and
mixed-provenance columns exit 2 instead of panicking or falling back to
the selftest expectation. It prints the recorded provenance in the text
summary and emits it in the `--json` report as:

```json
"kernel_provenance": {
  "kernel_commit": "6eb627effe3d01088c29ad34b9d9434141efd8a3",
  "kernel_version": "Linux version 7.4.0-rc7 ...",
  "kernel_release": "7.4.0-rc7"
}
```

(`kernel_provenance` is `null` when replay runs in expectation mode without
`--kernel-column`.) A provenance-less or mismatched column is never accepted
silently, so a recorded report always identifies the kernel that produced it.

## Manual/scheduled QEMU replay workflow (#175)

`.github/workflows/kernel-column.yml` records a real kernel column when
QEMU assets are available. It is `workflow_dispatch`-triggered with a weekly
`schedule` (Mondays 04:17 UTC) and never invokes `sudo` or any privileged
host command: QEMU runs as the runner user (TCG, or unprivileged KVM access
when the runner has it) and the guest handles its own initramfs mounts.

Required assets and environment (all user-owned):

- `QEMU_ASSETS` (default `fuzz-out/qemu-assets`; override with the dispatch
  input `assets_dir` or the repository variable `KERNEL_COLUMN_ASSETS`):
  - `bzImage` — bpf-next guest kernel built from the pinned commit; use
    `tools/kernel/unpriv.config` when dispatching with `use_unpriv: true`.
  - `rootfs.cpio.gz` — guest rootfs containing `/sbin/agent` and the `/init`
    9p loop, for example built with `tools/qemu-assets.sh --sample-initramfs`.
  `QEMU_KERNEL_IMG` / `QEMU_ROOTFS` may override those paths.
- Host tools on `PATH`: `qemu-system-x86_64`, `clang` (for
  `tools/selftest_corpus.py`), `git`, `python3`, and `cargo`/Rust (to build
  `replay`).
- Repository files: `tools/guest_replay.py` (#168), `tools/selftest_corpus.py`,
  `tools/validate_kernel_column.py`, `tools/qemu-share.sh`, `tools/qemu-boot.sh`.
- Provenance inputs: dispatch inputs `kernel_commit` / `kernel_version`, or
  defaults from `tools/kernel-baseline.env` (`KERNEL_COMMIT`, `KERNEL_VERSION`)
  and `tools/selftest-corpus.lock`. An abbreviated commit that prefixes the
  lock commit fetches the full pinned SHA; any other override must be a full
  40-hex SHA.
- Optional repository variable `KERNEL_COLUMN_RUNNER` selects the runner
  label (default `ubuntu-24.04`); a self-hosted runner must provide the
  assets above at the configured path.
- Dispatch `use_unpriv: true` adds `--use-unpriv --skip-fixups
  --only-prog-type none` for an unprivileged guest kernel.

The preflight step checks every asset/tool and fails closed with an explicit
`::error::` when anything is missing, on manual and scheduled runs alike.
It does **not** fabricate verdicts, fall back to selftest expectations, or
write a partial column. The remaining
steps extract the pinned selftest corpus, boot the guest over
`tools/qemu-share.sh --fresh` / `tools/qemu-boot.sh`, record the column with
`tools/guest_replay.py --kernel-commit ...`, stop the guest, validate the
JSONL with the expected provenance pin, build and run `replay
--kernel-column`, and upload `/tmp/kernel-column.jsonl` together with
`/tmp/replay-report.json` (which includes `kernel_provenance`). The workflow
does not commit or push artifacts; review and commit a validated column with
its report only when the provenance matches the intended pinned image.
