"""Unit tests for tools/guest_replay.py (#168).

The real guest is only available in the QEMU environment, so these tests
cover the host-side contract: manifest parsing, filtering/batching,
sidecar staging, the 9p share protocol run script, agent output parsing
(including non-verdict infrastructure failures), and kernel provenance.
A fake guest thread exercises the batch round-trip without QEMU.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "guest_replay.py"
spec = importlib.util.spec_from_file_location("guest_replay", MODULE_PATH)
guest_replay = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(guest_replay)


def row(row_id: str, **kwargs) -> guest_replay.ManifestRow:
    return guest_replay.ManifestRow(id=row_id, **kwargs)


def make_job(name: str, data: bytes = b"\x95\x00\x00\x00\x00\x00\x00\x00") -> guest_replay.Job:
    return guest_replay.Job(row=row(name), name=name, data=data)


class ManifestTests(unittest.TestCase):
    def test_reads_corpus_manifest_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.jsonl"
            path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "id": "jump__000",
                                "name": "jump-0",
                                "file": "jump.c",
                                "expected": "ACCEPT",
                                "errstr": None,
                                "result_unpriv": "REJECT",
                                "prog_type": None,
                                "fixups": [],
                            }
                        ),
                        json.dumps(
                            {
                                "id": "ctx__001",
                                "name": "ctx-1",
                                "expected": "REJECT",
                                "errstr": "bad",
                                "prog_type": "BPF_PROG_TYPE_SCHED_CLS",
                                "fixups": ["fixup_map_hash_8b"],
                            }
                        ),
                        "",
                    ]
                )
            )
            rows = guest_replay.read_manifest(path)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0].id, "jump__000")
        self.assertIsNone(rows[0].prog_type)
        self.assertEqual(rows[0].result_unpriv, "REJECT")
        self.assertEqual(rows[1].prog_type, "BPF_PROG_TYPE_SCHED_CLS")
        self.assertEqual(rows[1].fixups, ["fixup_map_hash_8b"])
        self.assertEqual(rows[1].expected, "REJECT")

    def test_rejects_bad_json_missing_id_and_duplicate_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.jsonl"
            path.write_text("{not json}\n")
            with self.assertRaises(guest_replay.ReplayError):
                guest_replay.read_manifest(path)
            path.write_text('{"name": "x"}\n')
            with self.assertRaises(guest_replay.ReplayError):
                guest_replay.read_manifest(path)
            path.write_text('{"id": "a"}\n{"id": "a"}\n')
            with self.assertRaises(guest_replay.ReplayError):
                guest_replay.read_manifest(path)


class FilterTests(unittest.TestCase):
    def test_skip_fixups_and_only_prog_type_none(self) -> None:
        rows = [
            row("plain", prog_type=None, fixups=[]),
            row("none-string", prog_type="none", fixups=[]),
            row("fixup", prog_type=None, fixups=["fixup_map_hash_8b"]),
            row("sched", prog_type="BPF_PROG_TYPE_SCHED_CLS", fixups=[]),
        ]
        selected, skipped = guest_replay.filter_rows(
            rows, skip_fixups=True, only_prog_type="none"
        )
        self.assertEqual([r.id for r in selected], ["plain", "none-string"])
        self.assertEqual(skipped, {"fixups": 1, "prog_type": 1})

    def test_only_prog_type_normalizes_spellings_and_ids(self) -> None:
        rows = [
            row("none", prog_type=None),
            row("xdp", prog_type="BPF_PROG_TYPE_XDP"),
            row("sched", prog_type="sched_cls"),
            row("num", prog_type="3"),
        ]
        selected, _ = guest_replay.filter_rows(rows, only_prog_type="xdp")
        self.assertEqual([r.id for r in selected], ["xdp"])
        selected, _ = guest_replay.filter_rows(rows, only_prog_type="BPF_PROG_TYPE_SCHED_CLS")
        self.assertEqual([r.id for r in selected], ["sched", "num"])
        selected, _ = guest_replay.filter_rows(rows, only_prog_type="3")
        self.assertEqual([r.id for r in selected], ["sched", "num"])
        selected, _ = guest_replay.filter_rows(rows, only_prog_type="none")
        self.assertEqual([r.id for r in selected], ["none"])


class JobPreparationTests(unittest.TestCase):
    def test_reads_program_bytes_and_sidecars(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            programs = Path(tmp) / "programs"
            programs.mkdir()
            (programs / "a__000.bin").write_bytes(b"\x95" + b"\x00" * 7)
            (programs / "a__000.maps").write_text(
                '{"1": {"map_type": "array", "key_size": 4, "value_size": 8, "max_entries": 1}}'
            )
            (programs / "b.bin").write_bytes(b"\xb7" + b"\x00" * 7)
            (programs / "b.progtype").write_text("xdp\n")
            rows = [
                row("a__000", prog_type=None),
                row("b", prog_type=None),
                row("missing"),
            ]
            jobs, missing = guest_replay.prepare_jobs(rows, programs)
        self.assertEqual([j.name for j in jobs], ["a__000", "b"])
        self.assertEqual(jobs[0].data, b"\x95" + b"\x00" * 7)
        self.assertIn(b'"map_type"', jobs[0].maps or b"")
        self.assertIsNone(jobs[0].prog_type)
        self.assertEqual(jobs[1].prog_type, "xdp")
        self.assertEqual([r.id for r in missing], ["missing"])

    def test_manifest_prog_type_wins_over_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            programs = Path(tmp) / "programs"
            programs.mkdir()
            (programs / "j.bin").write_bytes(b"\x95" + b"\x00" * 7)
            jobs, missing = guest_replay.prepare_jobs(
                [row("j", prog_type="BPF_PROG_TYPE_SCHED_CLS")], programs
            )
        self.assertEqual(missing, [])
        self.assertEqual(jobs[0].prog_type, "BPF_PROG_TYPE_SCHED_CLS")

    def test_chunk_jobs_splits_at_batch_size(self) -> None:
        jobs = [make_job(f"j{i:03d}") for i in range(205)]
        batches = guest_replay.chunk_jobs(jobs)
        self.assertEqual([len(b) for b in batches], [100, 100, 5])
        self.assertEqual(batches[0][0].name, "j000")
        self.assertEqual(batches[-1][-1].name, "j204")
        self.assertEqual(guest_replay.chunk_jobs([]), [])


class RunScriptTests(unittest.TestCase):
    def test_run_script_forwards_caps_and_records_provenance(self) -> None:
        script = guest_replay.render_run_script("unpriv")
        self.assertIn("--caps unpriv", script)
        self.assertIn("/proc/version", script)
        self.assertIn(guest_replay.GUEST_VERSION_FILE, script)
        self.assertIn(guest_replay.GUEST_NR_CPUS_FILE, script)
        self.assertIn("AGENT-TIMEOUT", script)
        self.assertIn("/mnt/host/batch-done", script)
        # canonical aliases map to the agent spelling
        self.assertIn("--caps cap-bpf", guest_replay.render_run_script("strict"))
        with self.assertRaises(guest_replay.ReplayError):
            guest_replay.render_run_script("root")

    def test_write_batch_stages_jobs_sidecars_and_markers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            share = Path(tmp) / "share"
            (share / "job").mkdir(parents=True)
            (share / "out").mkdir(parents=True)
            (share / "out/stale.out").write_text("old")
            (share / "batch-ready").write_text("stale")
            (share / "batch-done").write_text("stale")
            jobs = [
                guest_replay.Job(
                    row=row("a"),
                    name="a",
                    data=b"\x95" + b"\x00" * 7,
                    maps=b'{"1": {}}',
                    prog_type="BPF_PROG_TYPE_XDP",
                ),
                make_job("b"),
            ]
            guest_replay.write_batch(share, jobs, "unpriv", settle_delay=0)
            self.assertEqual((share / "job/a.bin").read_bytes(), b"\x95" + b"\x00" * 7)
            self.assertEqual((share / "job/a.bin.maps").read_bytes(), b'{"1": {}}')
            self.assertEqual(
                (share / "job/a.bin.progtype").read_text(),
                "BPF_PROG_TYPE_XDP\n",
            )
            self.assertTrue((share / "job/b.bin").is_file())
            self.assertEqual(
                (share / "manifest").read_text(),
                "a\nb\n",
            )
            run_sh = (share / "run.sh").read_text()
            self.assertIn("--caps unpriv", run_sh)
            self.assertTrue((share / "batch-ready").is_file())
            self.assertFalse((share / "batch-done").exists())
            self.assertFalse((share / "out/stale.out").exists())


class OutputParsingTests(unittest.TestCase):
    def test_accept(self) -> None:
        parsed = guest_replay.parse_agent_output("ACCEPT\n")
        self.assertEqual(parsed.verdict, "ACCEPT")
        self.assertIsNone(parsed.message)
        self.assertIsNone(parsed.insn_idx)
        self.assertIsNone(parsed.skip_reason)

    def test_reject_preserves_message_insn_idx_and_errno(self) -> None:
        parsed = guest_replay.parse_agent_output(
            "REJECT invalid mem access insn_idx=7 errno=13\n"
        )
        self.assertEqual(parsed.verdict, "REJECT")
        self.assertEqual(parsed.message, "invalid mem access")
        self.assertEqual(parsed.insn_idx, 7)
        self.assertEqual(parsed.errno, 13)

    def test_reject_without_insn_idx_and_with_log_tail(self) -> None:
        parsed = guest_replay.parse_agent_output(
            "REJECT invalid stack off=-520 size=8 errno=13\n"
            "AGENT_LOG: log len 10 bytes\n"
            "--- log head ---\n"
        )
        self.assertEqual(parsed.verdict, "REJECT")
        self.assertEqual(parsed.message, "invalid stack off=-520 size=8")
        self.assertIsNone(parsed.insn_idx)
        self.assertEqual(parsed.errno, 13)

    def test_infrastructure_failures_are_not_verdicts(self) -> None:
        cases = {
            "AGENT-TIMEOUT\n": "timeout",
            "REJECT cannot-read job file errno=2\n": "cannot-read",
            "REJECT invalid-program bytes errno=22\n": "invalid-program",
            "REJECT no-error-line errno=28\n": "no-error-line",
            "REJECT not-privileged errno=1\n": "not-privileged",
            "": "empty-output",
            "garbage\n": "unparsed-output",
        }
        for text, reason in cases.items():
            with self.subTest(text=text):
                parsed = guest_replay.parse_agent_output(text)
                self.assertIsNone(parsed.verdict)
                self.assertEqual(parsed.skip_reason, reason)


class ProvenanceTests(unittest.TestCase):
    def test_explicit_commit_and_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prov = guest_replay.read_provenance(
                tmp,
                kernel_commit="a30c772627b2ef4bc715332b1b04938a914556cd",
                kernel_version="Linux version 7.2.0-rc6-gf79066c78402 (x) #1",
            )
        self.assertEqual(prov.commit, "a30c772627b2ef4bc715332b1b04938a914556cd")
        self.assertEqual(prov.release, "7.2.0-rc6-gf79066c78402")
        self.assertIn("7.2.0-rc6", prov.version or "")

    def test_guest_files_supply_version_release_and_commit_hint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            share = Path(tmp)
            (share / guest_replay.GUEST_VERSION_FILE).write_text(
                "Linux version 7.2.0-rc6-gf79066c78402 (builder@host) "
                "(gcc 14.2.0) #1 SMP PREEMPT\n"
            )
            (share / guest_replay.GUEST_RELEASE_FILE).write_text(
                "7.2.0-rc6-gf79066c78402\n"
            )
            prov = guest_replay.read_provenance(share)
        self.assertEqual(prov.release, "7.2.0-rc6-gf79066c78402")
        self.assertEqual(prov.commit, "f79066c78402")
        self.assertTrue((prov.version or "").startswith("Linux version 7.2.0"))

    def test_guest_nr_cpus_file_supplies_cpu_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            share = Path(tmp)
            (share / guest_replay.GUEST_NR_CPUS_FILE).write_text("1\n")
            prov = guest_replay.read_provenance(share)
        self.assertEqual(prov.nr_cpu_ids, 1)
        self.assertEqual(prov.as_dict()["nr_cpu_ids"], 1)

    def test_explicit_nr_cpus_overrides_guest_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            share = Path(tmp)
            (share / guest_replay.GUEST_NR_CPUS_FILE).write_text("2\n")
            prov = guest_replay.read_provenance(share, nr_cpus=4)
        self.assertEqual(prov.nr_cpu_ids, 4)

    def test_invalid_guest_nr_cpus_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            share = Path(tmp)
            (share / guest_replay.GUEST_NR_CPUS_FILE).write_text("0\n")
            prov = guest_replay.read_provenance(share)
        self.assertIsNone(prov.nr_cpu_ids)

    def test_asset_directory_can_supply_commit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            share = Path(tmp) / "kernel-a30c772627b2-unpriv" / "share"
            share.mkdir(parents=True)
            prov = guest_replay.read_provenance(share)
        self.assertEqual(prov.commit, "a30c772627b2")
        self.assertIsNone(prov.version)
        self.assertIsNone(prov.release)

    def test_missing_provenance_is_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prov = guest_replay.read_provenance(tmp)
        self.assertEqual(
            prov.as_dict(),
            {
                "kernel_commit": None,
                "kernel_version": None,
                "kernel_release": None,
                "nr_cpu_ids": None,
            },
        )

    def test_column_row_is_replay_compatible_and_carries_provenance(self) -> None:
        job = make_job("a")
        parsed = guest_replay.ParsedOutput(
            verdict="REJECT", message="invalid mem access", insn_idx=7, errno=13
        )
        prov = guest_replay.KernelProvenance(
            commit="abc1234", version="Linux version 7.2.0", release="7.2.0"
        )
        column_row = guest_replay.build_column_row(
            job, parsed, caps="unpriv", provenance=prov
        )
        self.assertEqual(column_row["id"], "a")
        self.assertEqual(column_row["verdict"], "REJECT")
        self.assertEqual(column_row["message"], "invalid mem access")
        self.assertEqual(column_row["insn_idx"], 7)
        self.assertEqual(column_row["caps"], "unpriv")
        self.assertTrue(column_row["use_unpriv"])
        self.assertEqual(column_row["kernel_commit"], "abc1234")
        self.assertEqual(column_row["kernel_version"], "Linux version 7.2.0")
        self.assertEqual(column_row["kernel_release"], "7.2.0")
        # serialization must stay one-line JSONL
        encoded = json.dumps(column_row)
        self.assertNotIn("\n", encoded)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["id"], "a")
        self.assertEqual(decoded["verdict"], "REJECT")


class FakeGuest:
    """Simulate the guest /init + run.sh protocol for host tests."""

    def __init__(self, share: Path, callback):
        self.share = share
        self.callback = callback
        self.stop_requested = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_requested.set()
        self.thread.join(timeout=2)

    def _loop(self) -> None:
        while not self.stop_requested.is_set():
            run_sh = self.share / "run.sh"
            ready = self.share / "batch-ready"
            done = self.share / "batch-done"
            manifest = self.share / "manifest"
            if run_sh.is_file() and ready.is_file() and not done.exists():
                # the guest writes provenance during run.sh
                (self.share / guest_replay.GUEST_VERSION_FILE).write_text(
                    "Linux version 7.2.0-rc6-gf79066c78402 (fake) #1\n"
                )
                (self.share / guest_replay.GUEST_RELEASE_FILE).write_text(
                    "7.2.0-rc6-gf79066c78402\n"
                )
                try:
                    names = [
                        line.strip()
                        for line in manifest.read_text().splitlines()
                        if line.strip()
                    ]
                except FileNotFoundError:
                    # host cleaned up the batch between our checks
                    time.sleep(0.005)
                    continue
                for name in names:
                    job = self.share / "job" / f"{name}.bin"
                    if not job.exists():
                        continue
                    text = self.callback(name, job.read_bytes())
                    (self.share / "out" / f"{name}.out").write_text(text)
                    job.unlink(missing_ok=True)
                    for suffix in (".bin.maps", ".bin.progtype"):
                        (self.share / "job" / f"{name}{suffix}").unlink(
                            missing_ok=True
                        )
                # mark done before the host's idle check; host cleanup
                # removes the marker before the next batch
                done.write_text("1\n")
            time.sleep(0.005)


class BatchRoundTripTests(unittest.TestCase):
    def test_execute_jobs_parses_verdicts_and_skips_infra_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            share = Path(tmp) / "share"
            (share / "job").mkdir(parents=True)
            (share / "out").mkdir(parents=True)

            def verdict(name: str, _data: bytes) -> str:
                if name == "ok":
                    return "ACCEPT\n"
                if name == "bad":
                    return "REJECT invalid mem access insn_idx=2 errno=13\n"
                return "AGENT-TIMEOUT\n"

            guest = FakeGuest(share, verdict)
            guest.start()
            try:
                jobs = [
                    make_job("ok"),
                    make_job("bad"),
                    make_job("timeout"),
                ]
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
                    io.StringIO()
                ):
                    rows, skipped = guest_replay.execute_jobs(
                        share,
                        jobs,
                        "unpriv",
                        result_timeout=2.0,
                        retry_timeout=0.5,
                        settle_delay=0.01,
                    )
            finally:
                guest.stop()

        self.assertEqual([r["id"] for r in rows], ["ok", "bad"])
        self.assertEqual(rows[0]["verdict"], "ACCEPT")
        self.assertEqual(rows[1]["verdict"], "REJECT")
        self.assertEqual(rows[1]["message"], "invalid mem access")
        self.assertEqual(rows[1]["insn_idx"], 2)
        self.assertEqual(rows[1]["caps"], "unpriv")
        self.assertTrue(rows[1]["use_unpriv"])
        self.assertEqual(rows[1]["kernel_commit"], "f79066c78402")
        self.assertEqual(rows[1]["kernel_version"], "Linux version 7.2.0-rc6-gf79066c78402 (fake) #1")
        self.assertEqual(rows[1]["kernel_release"], "7.2.0-rc6-gf79066c78402")
        self.assertEqual([(job.name, reason) for job, reason in skipped], [("timeout", "timeout")])

    def test_execute_jobs_splits_multiple_batches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            share = Path(tmp) / "share"
            (share / "job").mkdir(parents=True)
            (share / "out").mkdir(parents=True)
            guest = FakeGuest(share, lambda _name, _data: "ACCEPT\n")
            guest.start()
            try:
                jobs = [make_job(f"j{i:03d}") for i in range(3)]
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
                    io.StringIO()
                ):
                    rows, skipped = guest_replay.execute_jobs(
                        share,
                        jobs,
                        "priv",
                        batch_size=2,
                        result_timeout=2.0,
                        retry_timeout=0.5,
                        settle_delay=0.01,
                    )
            finally:
                guest.stop()
        self.assertEqual([r["id"] for r in rows], ["j000", "j001", "j002"])
        self.assertEqual(skipped, [])
        self.assertFalse(rows[0]["use_unpriv"])

    def test_main_filters_and_writes_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            share = root / "share"
            (share / "job").mkdir(parents=True)
            (share / "out").mkdir(parents=True)
            programs = root / "programs"
            programs.mkdir()
            for name in ("keep", "fixup", "typed"):
                (programs / f"{name}.bin").write_bytes(b"\x95" + b"\x00" * 7)
            manifest = root / "manifest.jsonl"
            manifest.write_text(
                "\n".join(
                    [
                        json.dumps({"id": "keep", "name": "keep", "fixups": []}),
                        json.dumps(
                            {
                                "id": "fixup",
                                "name": "fixup",
                                "fixups": ["fixup_map_hash_8b"],
                            }
                        ),
                        json.dumps(
                            {
                                "id": "typed",
                                "name": "typed",
                                "prog_type": "BPF_PROG_TYPE_XDP",
                            }
                        ),
                    ]
                )
                + "\n"
            )
            out = root / "column.jsonl"
            guest = FakeGuest(
                share,
                lambda name, _data: "ACCEPT\n"
                if name == "keep"
                else "REJECT invalid mem access insn_idx=1 errno=13\n",
            )
            guest.start()
            try:
                with contextlib.redirect_stdout(io.StringIO()) as stdout:
                    with contextlib.redirect_stderr(io.StringIO()):
                        rc = guest_replay.main(
                            [
                                "--share",
                                str(share),
                                "--manifest",
                                str(manifest),
                                "--programs",
                                str(programs),
                                "--out",
                                str(out),
                                "--skip-fixups",
                                "--only-prog-type",
                                "none",
                                "--use-unpriv",
                            ]
                        )
            finally:
                guest.stop()
            lines = [json.loads(line) for line in out.read_text().splitlines() if line]
        self.assertEqual(rc, 0)
        self.assertEqual([line["id"] for line in lines], ["keep"])
        self.assertEqual(lines[0]["verdict"], "ACCEPT")
        self.assertEqual(lines[0]["insn_idx"], None)
        self.assertTrue(lines[0]["use_unpriv"])
        self.assertEqual(lines[0]["kernel_commit"], "f79066c78402")
        self.assertIn("selected 1/3 rows", stdout.getvalue())



class FlagTransportTests(unittest.TestCase):
    def test_normalize_flags_aliases_and_bitmasks(self) -> None:
        self.assertEqual(guest_replay.normalize_flags(None), "none")
        self.assertEqual(guest_replay.normalize_flags(""), "none")
        self.assertEqual(guest_replay.normalize_flags("none"), "none")
        self.assertEqual(guest_replay.normalize_flags(0), "none")
        self.assertEqual(guest_replay.normalize_flags("reg-invariants"), "reg-invariants")
        self.assertEqual(
            guest_replay.normalize_flags("BPF_F_TEST_RND_HI32,state_freq"),
            "rnd-hi32,state-freq",
        )
        self.assertEqual(guest_replay.normalize_flags(4 | 8 | 128), "rnd-hi32,state-freq,reg-invariants")
        self.assertEqual(guest_replay.normalize_flags(["reg-invariants", "rnd-hi32"]), "rnd-hi32,reg-invariants")
        with self.assertRaises(guest_replay.ReplayError):
            guest_replay.normalize_flags(True)

    def test_manifest_prog_flags_and_flags_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            programs = root / "programs"
            programs.mkdir()
            for name in ("a", "b", "c"):
                (programs / f"{name}.bin").write_bytes(b"\x95" + b"\x00" * 7)
            manifest = root / "manifest.jsonl"
            manifest.write_text(
                "\n".join(
                    [
                        json.dumps({"id": "a", "prog_flags": "reg-invariants"}),
                        json.dumps({"id": "b", "flags": "rnd-hi32,state-freq"}),
                        json.dumps({"id": "c"}),
                    ]
                )
                + "\n"
            )
            rows = guest_replay.read_manifest(manifest)
            jobs, missing = guest_replay.prepare_jobs(rows, programs)
            self.assertEqual(missing, [])
            self.assertEqual(
                {j.row.id: j.flags for j in jobs},
                {"a": "reg-invariants", "b": "rnd-hi32,state-freq", "c": "none"},
            )
            overridden, _ = guest_replay.prepare_jobs(
                rows, programs, flags="state-freq"
            )
            self.assertEqual({j.flags for j in overridden}, {"state-freq"})

    def test_write_batch_stages_flags_sidecar_and_run_script(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            share = Path(tmp) / "share"
            (share / "job").mkdir(parents=True)
            (share / "out").mkdir(parents=True)
            jobs = [
                guest_replay.Job(
                    row=row("a"), name="a", data=b"\x95" + b"\x00" * 7,
                    flags="reg-invariants",
                ),
            ]
            guest_replay.write_batch(share, jobs, "cap-bpf", settle_delay=0)
            self.assertEqual((share / "job/a.bin.flags").read_text(), "reg-invariants\n")
            script = (share / "run.sh").read_text()
            self.assertIn("--flags reg-invariants", script)
            self.assertIn("export AGENT_LOG_DIR=/mnt/host/out", script)
            self.assertIn("*.bin.flags", script)
            self.assertIn("/mnt/host/job/$name.bin.flags", script)

    def test_write_batch_mixed_flags_uses_sidecars_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            share = Path(tmp) / "share"
            (share / "job").mkdir(parents=True)
            (share / "out").mkdir(parents=True)
            jobs = [
                guest_replay.Job(row=row("a"), name="a", data=b"\x95" + b"\x00" * 7, flags="none"),
                guest_replay.Job(row=row("b"), name="b", data=b"\x95" + b"\x00" * 7, flags="reg-invariants"),
            ]
            guest_replay.write_batch(share, jobs, "priv", settle_delay=0)
            self.assertEqual((share / "job/a.bin.flags").read_text(), "none\n")
            self.assertEqual((share / "job/b.bin.flags").read_text(), "reg-invariants\n")
            self.assertNotIn(" --flags ", (share / "run.sh").read_text())

    def test_column_row_includes_flags_caps_and_prog_type(self) -> None:
        job = guest_replay.Job(
            row=row("a", prog_type="BPF_PROG_TYPE_XDP"),
            name="a",
            data=b"\x95" + b"\x00" * 7,
            flags="state-freq",
        )
        parsed = guest_replay.ParsedOutput(verdict="ACCEPT")
        column_row = guest_replay.build_column_row(
            job,
            parsed,
            caps="cap-bpf",
            provenance=guest_replay.KernelProvenance(),
        )
        self.assertEqual(column_row["prog_flags"], "state-freq")
        self.assertEqual(column_row["caps"], "cap-bpf")
        self.assertEqual(column_row["prog_type"], "BPF_PROG_TYPE_XDP")
        sidecar_job = guest_replay.Job(
            row=row("b"), name="b", data=b"\x95" + b"\x00" * 7,
            prog_type="xdp", flags="rnd-hi32",
        )
        row2 = guest_replay.build_column_row(
            sidecar_job, parsed, caps="priv",
            provenance=guest_replay.KernelProvenance(),
        )
        self.assertEqual(row2["prog_type"], "xdp")
        self.assertEqual(row2["prog_flags"], "rnd-hi32")

    def test_invalid_and_unsupported_flag_prefixes_are_infra_failures(self) -> None:
        for text, reason in {
            "REJECT invalid-flags bad token errno=22\n": "invalid-flags",
            "REJECT unsupported-flag rnd-hi32 errno=22\n": "unsupported-flag",
        }.items():
            parsed = guest_replay.parse_agent_output(text)
            self.assertIsNone(parsed.verdict)
            self.assertEqual(parsed.skip_reason, reason)

    def test_keep_logs_collects_full_logs_beside_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            share = root / "share"
            (share / "job").mkdir(parents=True)
            (share / "out").mkdir(parents=True)
            log_dir = root / "logs"

            def callback(name: str, _data: bytes) -> str:
                (share / "out" / f"{name}.log").write_text(
                    f"full log for {name}\n"
                )
                return "ACCEPT\n"

            guest = FakeGuest(share, callback)
            guest.start()
            try:
                jobs = [make_job("ok")]
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    rows, skipped = guest_replay.execute_jobs(
                        share,
                        jobs,
                        "priv",
                        result_timeout=2.0,
                        retry_timeout=0.5,
                        settle_delay=0.01,
                        log_dir=log_dir,
                    )
            finally:
                guest.stop()
            self.assertEqual(skipped, [])
            self.assertEqual((log_dir / "ok.log").read_text(), "full log for ok\n")
            self.assertEqual(rows[0]["log_path"], str(log_dir / "ok.log"))
            self.assertEqual(len(rows[0]["log_sha256"]), 64)


class FlagSidecarRoundTripTests(unittest.TestCase):
    def test_guest_run_script_receives_per_job_flags_and_cleans_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            share = Path(tmp) / "share"
            (share / "job").mkdir(parents=True)
            (share / "out").mkdir(parents=True)
            observed: dict[str, str] = {}

            def callback(name: str, _data: bytes) -> str:
                sidecar = share / "job" / f"{name}.bin.flags"
                observed[name] = sidecar.read_text().strip()
                return "ACCEPT\n"

            guest = FakeGuest(share, callback)
            guest.start()
            try:
                jobs = [
                    guest_replay.Job(row=row("a"), name="a", data=b"\x95" + b"\x00" * 7, flags="none"),
                    guest_replay.Job(row=row("b"), name="b", data=b"\x95" + b"\x00" * 7, flags="state-freq"),
                ]
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    rows, _ = guest_replay.execute_jobs(
                        share,
                        jobs,
                        "priv",
                        result_timeout=2.0,
                        retry_timeout=0.5,
                        settle_delay=0.01,
                    )
            finally:
                guest.stop()
        self.assertEqual(observed, {"a": "none", "b": "state-freq"})
        self.assertEqual({r["id"]: r["prog_flags"] for r in rows}, {"a": "none", "b": "state-freq"})


if __name__ == "__main__":
    unittest.main()
