"""Unit tests for tools/selftest_corpus.py (#138).

The extraction itself needs a kernel tree and clang, so CI runs it as a
separate job; these tests cover the parsing helpers that decide what a
test case is, which is where silent corpus drift would originate.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import shutil
import struct
import tempfile
import textwrap
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "selftest_corpus.py"
spec = importlib.util.spec_from_file_location("selftest_corpus", MODULE_PATH)
corpus = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(corpus)


FRAGMENT = """
{
    "basic",
    .insns = {
        BPF_MOV64_IMM(BPF_REG_0, 0),
        ((struct bpf_insn) {
            .code = BPF_ALU64 | BPF_MOV | BPF_K,
            .dst_reg = BPF_REG_0,
            .imm = 42,
        }),
        BPF_EXIT_INSN(),
    },
    .result = ACCEPT,
    .result_unpriv = REJECT,
    .errstr_unpriv = "not allowed",
},
{
    "brace in string } and nested {",
    .insns = {
        ((struct bpf_insn) { .code = BPF_JMP | BPF_EXIT }),
    },
    .result = REJECT,
    .errstr = "bad { thing",
},
"""


class SplitTests(unittest.TestCase):
    def test_splits_top_level_blocks_only(self) -> None:
        blocks = corpus.split_tests(FRAGMENT)
        self.assertEqual(len(blocks), 2)
        self.assertIn('"basic"', blocks[0])
        self.assertIn("brace in string", blocks[1])

    def test_ignores_braces_in_strings(self) -> None:
        blocks = corpus.split_tests(FRAGMENT)
        self.assertTrue(blocks[0].startswith("{") and blocks[0].endswith("}"))


class InsnSectionTests(unittest.TestCase):
    def test_takes_balanced_insns_block(self) -> None:
        section = corpus.insn_section(corpus.split_tests(FRAGMENT)[0])
        self.assertTrue(section.startswith("{"))
        self.assertTrue(section.endswith("}"))
        self.assertIn("BPF_EXIT_INSN()", section)

    def test_missing_insns_is_empty(self) -> None:
        self.assertEqual(corpus.insn_section('{ "x", .result = ACCEPT }'), "")


class FieldExprTests(unittest.TestCase):
    def test_unwraps_struct_bpf_insn_fields(self) -> None:
        section = corpus.insn_section(corpus.split_tests(FRAGMENT)[0])
        fields = corpus.field_exprs(section)
        self.assertEqual(len(fields), 1)
        self.assertEqual(fields[0]["code"], "BPF_ALU64 | BPF_MOV | BPF_K")
        self.assertEqual(fields[0]["dst_reg"], "BPF_REG_0")
        self.assertEqual(fields[0]["imm"], "42")
        # the BPF_MOV64_IMM(...) macro form is not a struct literal
        self.assertEqual(len(fields[0]), 3)


class EncodeTests(unittest.TestCase):
    def test_kernel_bpf_insn_layout(self) -> None:
        raw = corpus.encode(0x07, 1, 2, -2, 0x11223344)
        self.assertEqual(raw[0], 0x07)
        self.assertEqual(raw[1], 0x21)  # src << 4 | dst
        self.assertEqual(raw[2:4], (-2).to_bytes(2, "little", signed=True))
        self.assertEqual(raw[4:8], (0x11223344).to_bytes(4, "little"))

    def test_negative_imm_is_masked(self) -> None:
        raw = corpus.encode(0xB7, 0, 0, 0, -1)
        self.assertEqual(raw[4:8], b"\xff\xff\xff\xff")


class FieldParsingTests(unittest.TestCase):
    def test_scalar_and_string_fields(self) -> None:
        block = corpus.split_tests(FRAGMENT)[0]
        self.assertEqual(corpus.scalar_field(block, "result"), "ACCEPT")
        self.assertEqual(corpus.scalar_field(block, "result_unpriv"), "REJECT")
        self.assertEqual(corpus.string_field(block, "errstr_unpriv"), "not allowed")
        self.assertIsNone(corpus.string_field(block, "missing"))

    def test_strip_comments(self) -> None:
        self.assertEqual(corpus.strip_comments("a /* { */ b"), "a   b")


class LockTests(unittest.TestCase):
    def test_check_lock_reports_every_drift(self) -> None:
        facts = {
            "fragments": 3,
            "programs": 10,
            "skipped": 1,
            "catalog_sha256": "abc",
        }
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / "lock.json"
            lock.write_text(
                json.dumps(
                    {
                        "kernel_commit": "deadbeef",
                        "fragments": 3,
                        "programs": 9,
                        "skipped": 1,
                        "catalog_sha256": "abc",
                    }
                )
            )
            problems = corpus.check_lock(lock, facts)
            self.assertEqual(len(problems), 1)
            self.assertIn("programs", problems[0])

    def test_check_lock_clean(self) -> None:
        facts = {
            "fragments": 3,
            "programs": 10,
            "skipped": 1,
            "catalog_sha256": "abc",
        }
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / "lock.json"
            lock.write_text(json.dumps({"kernel_commit": "x", **facts}))
            self.assertEqual(corpus.check_lock(lock, facts), [])


class ParseArgsTests(unittest.TestCase):
    def test_default_excludes_progs(self) -> None:
        args = corpus.parse_args(["--tree", "/k", "--out", "/o"])
        self.assertFalse(args.include_progs)
        self.assertIsNone(args.progs_dir)

    def test_include_progs_options(self) -> None:
        args = corpus.parse_args(
            ["--tree", "/k", "--out", "/o", "--include-progs", "--progs-dir", "/p"]
        )
        self.assertTrue(args.include_progs)
        self.assertEqual(args.progs_dir, Path("/p"))

    def test_progs_dir_requires_include_progs(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                corpus.parse_args(["--tree", "/k", "--out", "/o", "--progs-dir", "/p"])


class ProgMetadataTests(unittest.TestCase):
    def test_section_to_prog_type(self) -> None:
        self.assertEqual(
            corpus.prog_type_from_section("socket"), "BPF_PROG_TYPE_SOCKET_FILTER"
        )
        self.assertEqual(
            corpus.prog_type_from_section("?tc"), "BPF_PROG_TYPE_SCHED_CLS"
        )
        self.assertEqual(
            corpus.prog_type_from_section("cgroup/skb"), "BPF_PROG_TYPE_CGROUP_SKB"
        )
        self.assertEqual(
            corpus.prog_type_from_section("fentry/bpf_fentry_test1"),
            "BPF_PROG_TYPE_TRACING",
        )
        self.assertEqual(
            corpus.prog_type_from_section("raw_tp/sys_enter"),
            "BPF_PROG_TYPE_RAW_TRACEPOINT",
        )
        self.assertIsNone(corpus.prog_type_from_section("unknown/kind"))
        self.assertIsNone(corpus.prog_type_from_section(None))

    def test_prog_attrs_handles_success_failure_skip_and_unpriv(self) -> None:
        source = textwrap.dedent(
            """
            SEC("socket")
            __success
            int ok_fn(void *ctx) { return 0; }

            SEC("tc")
            __failure
            __msg("bad ) }")
            int bad_fn(void *ctx) { return 1; }

            SEC("xdp")
            __skip("not on this arch")
            int skipped_fn(void *ctx) { return 0; }

            SEC("socket")
            __failure_unpriv
            int unpriv_fn(void *ctx) { return 0; }
            """
        )
        ok = corpus.prog_attrs(source, "ok_fn")
        self.assertEqual(ok["section"], "socket")
        self.assertEqual(ok["expected"], "ACCEPT")
        self.assertFalse(ok["skip"])
        bad = corpus.prog_attrs(source, "bad_fn")
        self.assertEqual(bad["section"], "tc")
        self.assertEqual(bad["expected"], "REJECT")
        skipped = corpus.prog_attrs(source, "skipped_fn")
        self.assertTrue(skipped["skip"])
        unpriv = corpus.prog_attrs(source, "unpriv_fn")
        self.assertEqual(unpriv["expected"], "ACCEPT")
        self.assertEqual(unpriv["result_unpriv"], "REJECT")

    def test_prog_attrs_defaults_when_function_missing(self) -> None:
        attrs = corpus.prog_attrs("int other(void) { return 0; }", "missing")
        self.assertIsNone(attrs["section"])
        self.assertEqual(attrs["expected"], "ACCEPT")
        self.assertFalse(attrs["skip"])

    def test_prog_compile_cmd_uses_bpf_target_and_arch(self) -> None:
        cmd = corpus.prog_compile_cmd(
            Path("/k/progs/x.c"),
            Path("/k"),
            Path("/k/tools/testing/selftests/bpf"),
            "clang",
            Path("/tmp/x.o"),
        )
        self.assertIn("-target", cmd)
        self.assertTrue(any(arg.startswith("bpf") for arg in cmd))
        self.assertIn("-c", cmd)
        self.assertEqual(cmd[-1], "/tmp/x.o")


def build_elf64(
    sections: list[tuple[str, int, bytes]],
    symbols: list[tuple[str, int, int, int]],
    relocs: list[tuple[int, list[tuple[int, int]]]] | None = None,
) -> bytes:
    """Build a minimal little-endian ELF64 for parser tests."""
    relocs = relocs or []
    endian = "<"
    n_sec = len(sections)
    symtab_idx = 1 + n_sec + len(relocs)
    strtab_idx = symtab_idx + 1
    shstrtab_idx = symtab_idx + 2

    strtab = bytearray(b"\0")
    sym_offsets: list[int] = []
    for name, _shndx, _value, _size in symbols:
        sym_offsets.append(len(strtab))
        strtab.extend(name.encode() + b"\0")
    symtab = bytearray(struct.pack(endian + "IBBHQQ", 0, 0, 0, 0, 0, 0))
    for (name, shndx, value, size), name_off in zip(symbols, sym_offsets):
        symtab.extend(
            struct.pack(
                endian + "IBBHQQ", name_off, (1 << 4) | 2, 0, shndx, value, size
            )
        )

    meta: list[dict[str, object]] = [
        {"name": "", "type": 0, "flags": 0, "data": b"", "link": 0, "info": 0, "entsize": 0}
    ]
    for name, flags, data in sections:
        meta.append(
            {"name": name, "type": 1, "flags": flags, "data": data, "link": 0, "info": 0, "entsize": 0}
        )
    for target, entries in relocs:
        rel = bytearray()
        for sym_index, offset in entries:
            rel.extend(struct.pack(endian + "QQ", offset, ((sym_index + 1) << 32) | 0))
        meta.append(
            {
                "name": ".rel" + sections[target - 1][0],
                "type": 9,
                "flags": 0,
                "data": bytes(rel),
                "link": symtab_idx,
                "info": target,
                "entsize": 16,
            }
        )
    meta.append(
        {
            "name": ".symtab",
            "type": 2,
            "flags": 0,
            "data": bytes(symtab),
            "link": strtab_idx,
            "info": 1,
            "entsize": 24,
        }
    )
    meta.append(
        {"name": ".strtab", "type": 3, "flags": 0, "data": bytes(strtab), "link": 0, "info": 0, "entsize": 0}
    )

    shstr = bytearray(b"\0")
    name_offsets: list[int] = []
    for sec in meta:
        name_offsets.append(len(shstr))
        if sec["name"]:
            shstr.extend(str(sec["name"]).encode() + b"\0")
    meta.append(
        {"name": ".shstrtab", "type": 3, "flags": 0, "data": bytes(shstr), "link": 0, "info": 0, "entsize": 0}
    )
    name_offsets.append(len(shstr))
    shstr.extend(b".shstrtab\0")
    # update shstrtab's own data now that its name was appended
    meta[-1]["data"] = bytes(shstr)

    body = bytearray()
    offsets: list[int] = []
    for sec in meta:
        while (64 + len(body)) % 8:
            body.append(0)
        offsets.append(64 + len(body))
        body.extend(sec["data"])
    while (64 + len(body)) % 8:
        body.append(0)
    shoff = 64 + len(body)

    ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + b"\0" * 8
    header = ident + struct.pack(
        endian + "HHIQQQIHHHHHH",
        1,
        247,
        1,
        0,
        0,
        shoff,
        0,
        64,
        0,
        0,
        64,
        len(meta),
        shstrtab_idx,
    )
    table = bytearray()
    for i, sec in enumerate(meta):
        table.extend(
            struct.pack(
                endian + "IIQQQQIIQQ",
                name_offsets[i],
                int(sec["type"]),
                int(sec["flags"]),
                0,
                offsets[i],
                len(sec["data"]),
                int(sec["link"]),
                int(sec["info"]),
                8,
                int(sec["entsize"]),
            )
        )
    assert len(header) == 64
    return header + bytes(body) + bytes(table)


class ElfProgramsTests(unittest.TestCase):
    def test_extracts_executable_symbols_and_fixups(self) -> None:
        data = build_elf64(
            sections=[
                ("socket", 0x6, b"\x01" * 16),
                (".maps", 0x3, b"\x00" * 8),
                (".text", 0x6, b"\x02" * 16),
            ],
            symbols=[("prog_one", 1, 0, 16), ("my_map", 2, 0, 8)],
            relocs=[(1, [(1, 0)])],
        )
        progs = corpus.elf_programs(data)
        self.assertEqual(len(progs), 1)
        self.assertEqual(progs[0]["name"], "prog_one")
        self.assertEqual(progs[0]["section"], "socket")
        self.assertEqual(progs[0]["insn_cnt"], 2)
        self.assertEqual(progs[0]["bytes"], b"\x01" * 16)
        self.assertEqual(progs[0]["fixups"], ["my_map"])

    def test_falls_back_to_whole_section_without_symbols(self) -> None:
        data = build_elf64(
            sections=[("xdp", 0x6, b"\x03" * 8)], symbols=[]
        )
        progs = corpus.elf_programs(data)
        self.assertEqual(len(progs), 1)
        self.assertEqual(progs[0]["name"], "xdp")
        self.assertEqual(progs[0]["insn_cnt"], 1)

    def test_malformed_elf_returns_empty(self) -> None:
        self.assertEqual(corpus.elf_programs(b"not elf"), [])
        self.assertEqual(corpus.elf_programs(b"\x7fELF"), [])


class ExtractProgsTests(unittest.TestCase):
    PROG_SOURCE = textwrap.dedent(
        """
        #define SEC(name) __attribute__((section(name), used))
        #define __uint(name, val) int (*name)[val]
        #define __success __attribute__((btf_decl_tag("comment:1:test_expect_success")))
        #define __failure __attribute__((btf_decl_tag("comment:2:test_expect_failure")))
        #define BPF_MAP_TYPE_ARRAY 2
        struct {
            __uint(type, BPF_MAP_TYPE_ARRAY);
            __uint(max_entries, 4);
        } my_map SEC(".maps");
        SEC("socket")
        __success
        int simple_socket(void *ctx) { return 0; }
        SEC("tc")
        __failure
        int failing_tc(void *ctx) { return 1; }
        """
    )

    def test_missing_progs_dir_is_graceful(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp) / "tree"
            (tree / "tools/testing/selftests/bpf").mkdir(parents=True)
            result = corpus.extract_progs(tree, Path(tmp) / "out", "clang")
            self.assertEqual(result["fragments"], 0)
            self.assertEqual(result["rows"], [])
            self.assertTrue(result["errors"])

    @unittest.skipUnless(shutil.which("clang"), "clang is required")
    def test_extracts_programs_and_skips_compile_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree = root / "tree"
            progs = tree / "tools/testing/selftests/bpf/progs"
            progs.mkdir(parents=True)
            (progs / "simple.c").write_text(self.PROG_SOURCE)
            (progs / "broken.c").write_text("#error intentionally broken\n")
            out = root / "out"
            result = corpus.extract_progs(tree, out, "clang")
            self.assertEqual(result["fragments"], 2)
            self.assertEqual(result["compile_failures"], 1)
            self.assertEqual(result["skipped"], 1)
            rows = {row["name"]: row for row in result["rows"]}
            self.assertEqual(set(rows), {"simple_socket", "failing_tc"})
            simple = rows["simple_socket"]
            self.assertEqual(simple["id"], "progs_simple__simple_socket")
            self.assertEqual(simple["expected"], "ACCEPT")
            self.assertEqual(simple["prog_type"], "BPF_PROG_TYPE_SOCKET_FILTER")
            self.assertEqual(simple["insn_cnt"], 2)
            # the dead ``maps`` manifest field is gone (#246)
            self.assertNotIn("maps", simple)
            self.assertEqual(simple["fixups"], [])
            self.assertEqual(rows["failing_tc"]["expected"], "REJECT")
            self.assertEqual(rows["failing_tc"]["prog_type"], "BPF_PROG_TYPE_SCHED_CLS")
            for row in rows.values():
                self.assertEqual(
                    (out / "programs" / f"{row['id']}.bin").stat().st_size,
                    row["insn_cnt"] * 8,
                )

    @unittest.skipUnless(shutil.which("clang"), "clang is required")
    def test_skips_rows_with_unresolved_relocations(self) -> None:
        # A map reference leaves an unrelocated ld_imm64 (src_reg = 0,
        # imm = 0) in the emitted bytecode and no .maps sidecar is written,
        # so such a row would claim ACCEPT for a program the kernel rejects
        # (#246).  It is dropped at the source, like gap_mine::load_selftest
        # drops rows with fixups.
        source = textwrap.dedent(
            """
            #define SEC(name) __attribute__((section(name), used))
            #define __uint(name, val) int (*name)[val]
            #define BPF_MAP_TYPE_ARRAY 2
            static void *(*bpf_map_lookup_elem)(void *map, const void *key) = (void *) 1;
            struct {
                __uint(type, BPF_MAP_TYPE_ARRAY);
                __uint(max_entries, 4);
            } my_map SEC(".maps");
            SEC("socket")
            int lookup_socket(void *ctx) {
                int key = 0;
                int *v = bpf_map_lookup_elem(&my_map, &key);
                return v ? *v : 0;
            }
            SEC("tc")
            int plain_tc(void *ctx) { return 0; }
            """
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree = root / "tree"
            progs = tree / "tools/testing/selftests/bpf/progs"
            progs.mkdir(parents=True)
            (progs / "maps.c").write_text(source)
            out = root / "out"
            result = corpus.extract_progs(tree, out, "clang")
            rows = {row["name"]: row for row in result["rows"]}
            self.assertEqual(set(rows), {"plain_tc"})
            self.assertEqual(result["skipped"], 1)
            self.assertEqual(rows["plain_tc"]["fixups"], [])
            self.assertNotIn("maps", rows["plain_tc"])
            emitted = sorted(p.name for p in (out / "programs").iterdir())
            self.assertEqual(emitted, [f"{rows['plain_tc']['id']}.bin"])
            self.assertFalse(
                (out / "programs" / "progs_maps__lookup_socket.bin").exists()
            )


if __name__ == "__main__":
    unittest.main()
