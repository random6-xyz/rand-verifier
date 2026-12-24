#!/usr/bin/env python3
"""Extract the legacy verifier selftests into a replayable corpus (#138).

The kernel tree ships ~1k labelled bytecode tests under
``tools/testing/selftests/bpf/verifier/*.c``.  They are C fragments
(``{ "name", .insns = {...}, .result = ACCEPT, ... },``) that rely on the
``BPF_*_INSN`` helper macros from ``tools/include/linux/filter.h``.

This tool preprocesses each fragment with clang (no compilation, only
``-E``), resolves every ``struct bpf_insn`` field expression (including
``__builtin_offsetof(...)`` forms) to an integer, and writes:

  <out>/programs/<file>__<n>.bin   raw bytecode (replayable)
  <out>/manifest.jsonl             id, name, expected verdict, errstr,
                                   prog_type, insn count, fixups

Expected verdicts are the kernel selftest expectations (``REJECT``,
``ACCEPT``, ``VERBOSE_ACCEPT``); they are ground truth for the *kernel*,
not necessarily for rand-verifier's models - that is exactly what makes
the corpus useful as a differential oracle.

The corpus is pinned by ``tools/selftest-corpus.lock``: the bpf-next
commit, the fragment/program counts and a catalog hash over
``id<TAB>name<TAB>expected``.  ``--check-lock`` verifies the extraction
against the lock so CI notices when the kernel selftests change shape.

Usage:

    python3 tools/selftest_corpus.py --tree <kernel> --out <dir>
    python3 tools/selftest_corpus.py --tree <kernel> --out <dir> --check-lock
    python3 tools/selftest_corpus.py --tree <kernel> --out <dir> --include-progs
    python3 tools/selftest_corpus.py --write-lock tools/selftest-corpus.lock \
        --tree <kernel> --out <dir> --commit <sha>

``--include-progs`` is opt-in: it additionally compiles
``progs/*.c`` with clang's BPF target and extracts every SEC() program's
bytecode plus simple prog_type/map metadata.  Files that fail to compile
(missing generated headers such as vmlinux.h, kernel-version-specific
features) are skipped gracefully.  The default invocation still extracts
only ``verifier/*.c`` so the pinned corpus lock stays stable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

LOCK_PATH = Path(__file__).resolve().parent / "selftest-corpus.lock"

INSN_RE = re.compile(
    r"\(\s*\(\s*struct\s+bpf_insn\s*\)\s*\{([^}]*)\}\s*\)", re.S
)
FIELD_RE = re.compile(r"\.(\w+)\s*=\s*(.*?)(?=,\s*\.|,\s*$|\Z)", re.S)


def preprocess(fragment: Path, tree: Path, bpf_dir: Path, cc: str) -> str:
    wrapper = bpf_dir / ".rv_extract_wrap.c"
    rel = fragment.relative_to(bpf_dir)
    wrapper.write_text(
        "#include <linux/bpf.h>\n"
        "#include <linux/filter.h>\n"
        "#include <linux/if_ether.h>\n"
        "#include <linux/ip.h>\n"
        "#include <linux/ipv6.h>\n"
        "#include <linux/tcp.h>\n"
        "#include <linux/udp.h>\n"
        "#include <linux/if_packet.h>\n"
        "#include <stddef.h>\n"
        "#include <stdint.h>\n"
        "#include <stdbool.h>\n"
        "#include <limits.h>\n"
        "#ifndef INSN_OFF_MASK\n"
        "#define INSN_OFF_MASK ((__s16)0xFFFF)\n"
        "#define INSN_IMM_MASK ((__s32)0xFFFFFFFF)\n"
        "#endif\n"
        "#ifndef offsetofend\n"
        "#define sizeof_field(TYPE, MEMBER) sizeof((((TYPE *)0)->MEMBER))\n"
        "#define offsetofend(TYPE, MEMBER) "
        "(offsetof(TYPE, MEMBER) + sizeof_field(TYPE, MEMBER))\n"
        "#endif\n"
        f'#include "{rel}"\n'
    )
    cmd = [
        cc,
        "-E",
        f"-I{tree / 'tools/include'}",
        f"-I{tree / 'tools/lib'}",
        f"-I{bpf_dir}",
    ]
    try:
        out = subprocess.run(
            cmd + [str(wrapper)], capture_output=True, text=True, check=True
        ).stdout
    finally:
        wrapper.unlink(missing_ok=True)
    marker = re.compile(
        r'^#\s*1\s+"(?:[^"]*/)?' + re.escape(str(rel)) + r'"\s+1\s*$',
        re.M,
    )
    m = marker.search(out)
    body = out[m.end():] if m else out
    end = body.rfind("# ")
    if end > 0:
        body = body[:end]
    return body


def split_tests(body: str) -> list[str]:
    """Split the fragment into top-level `{ ... },` test blocks."""
    blocks: list[str] = []
    depth = 0
    start = None
    in_str = False
    esc = False
    for i, ch in enumerate(body):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                blocks.append(body[start : i + 1])
                start = None
    return blocks


def strip_comments(text: str) -> str:
    return re.sub(r"/\*.*?\*/", " ", text, flags=re.S)


def insn_section(block: str) -> str:
    m = re.search(r"\.insns\s*=\s*\{", block)
    if not m:
        return ""
    depth = 0
    start = m.end() - 1
    for i in range(start, len(block)):
        if block[i] == "{":
            depth += 1
        elif block[i] == "}":
            depth -= 1
            if depth == 0:
                return block[start : i + 1]
    return ""


def field_exprs(section: str) -> list[dict[str, str]]:
    out = []
    for fields in INSN_RE.findall(section):
        out.append({name: expr.strip() for name, expr in FIELD_RE.findall(fields)})
    return out


def resolve_constants(tree: Path, exprs: set[str], cc: str) -> dict[str, int]:
    """Resolve every expression by compiling one C printer.

    Pure BPF_* / INSN_* / limits expressions could be evaluated in
    Python, but `__builtin_offsetof(struct __sk_buff, cb)` and similar
    forms need a real C compiler - so everything goes through clang.
    """
    bpf_dir = tree / "tools/testing/selftests/bpf"
    cfile = bpf_dir / ".rv_consts.c"
    exe = bpf_dir / ".rv_consts.bin"
    lines = [
        "#include <linux/bpf.h>",
        "#include <linux/filter.h>",
        "#include <linux/if_ether.h>",
        "#include <linux/ip.h>",
        "#include <linux/ipv6.h>",
        "#include <linux/tcp.h>",
        "#include <linux/udp.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <limits.h>",
        "#define INSN_OFF_MASK ((__s16)0xFFFF)",
        "#define INSN_IMM_MASK ((__s32)0xFFFFFFFF)",
        "#define sizeof_field(TYPE, MEMBER) sizeof((((TYPE *)0)->MEMBER))",
        "#define offsetofend(TYPE, MEMBER) "
        "(offsetof(TYPE, MEMBER) + sizeof_field(TYPE, MEMBER))",
        "#include <stdio.h>",
        "int main(void){",
    ]
    ordered = sorted(exprs)
    for i, expr in enumerate(ordered):
        lines.append(f'printf("{i} %lld\\n", (long long)({expr}));')
    lines.append("return 0;}")
    active = set(range(len(ordered)))
    try:
        for _ in range(20):
            body = [
                ln
                for ln in lines
                if not ln.startswith('printf("')
                or int(ln.split('"')[1].split()[0]) in active
            ]
            cfile.write_text("\n".join(body))
            proc = subprocess.run(
                [
                    cc,
                    f"-I{tree / 'tools/include'}",
                    f"-I{tree / 'tools/lib'}",
                    str(cfile),
                    "-o",
                    str(exe),
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0:
                break
            # drop the expressions clang could not resolve and retry
            bad = {
                int(m.group(1))
                for m in re.finditer(r'printf\("(\d+) ', proc.stderr)
            }
            bad &= active
            if not bad:
                raise RuntimeError(proc.stderr[:4000])
            active -= bad
        else:
            raise RuntimeError("constant resolution did not converge")
        values: dict[str, int] = {}
        for line in subprocess.run(
            [str(exe)], capture_output=True, text=True, check=True
        ).stdout.splitlines():
            idx, value = line.split()
            values[ordered[int(idx)]] = int(value)
        return values
    finally:
        cfile.unlink(missing_ok=True)
        exe.unlink(missing_ok=True)


def scalar_field(block: str, name: str) -> str | None:
    m = re.search(rf"\.{name}\s*=\s*([^,\n}}]+)", block)
    return m.group(1).strip() if m else None


def string_field(block: str, name: str) -> str | None:
    m = re.search(rf'\.{name}\s*=\s*"((?:[^"\\]|\\.)*)"', block)
    return m.group(1) if m else None


def encode(code: int, dst: int, src: int, off: int, imm: int) -> bytes:
    b = bytearray(8)
    b[0] = code & 0xFF
    b[1] = (dst & 0xF) | ((src & 0xF) << 4)
    b[2:4] = off.to_bytes(2, "little", signed=True)
    b[4:8] = (imm & 0xFFFFFFFF).to_bytes(4, "little")
    return bytes(b)


# ---- opt-in progs/*.c extraction ------------------------------------------

# SEC("...") section names used by selftests, mapped to the prog_type
# spelling the corpus manifest and ``ProgType::parse`` understand.  The
# mapping is deliberately conservative: unknown sections leave prog_type
# as None instead of guessing.
SEC_PROG_TYPES = {
    "socket": "BPF_PROG_TYPE_SOCKET_FILTER",
    "sk_msg": "BPF_PROG_TYPE_SK_MSG",
    "sk_skb": "BPF_PROG_TYPE_SK_SKB",
    "sk_reuseport": "BPF_PROG_TYPE_SK_REUSEPORT",
    "sockops": "BPF_PROG_TYPE_SOCK_OPS",
    "tc": "BPF_PROG_TYPE_SCHED_CLS",
    "classifier": "BPF_PROG_TYPE_SCHED_CLS",
    "action": "BPF_PROG_TYPE_SCHED_ACT",
    "xdp": "BPF_PROG_TYPE_XDP",
    "xdp.frags": "BPF_PROG_TYPE_XDP",
    "xdp.frags/devmap": "BPF_PROG_TYPE_XDP",
    "xdp/devmap": "BPF_PROG_TYPE_XDP",
    "syscall": "BPF_PROG_TYPE_SYSCALL",
    "perf_event": "BPF_PROG_TYPE_PERF_EVENT",
    "flow_dissector": "BPF_PROG_TYPE_FLOW_DISSECTOR",
    "lwt_in": "BPF_PROG_TYPE_LWT_IN",
    "lwt_out": "BPF_PROG_TYPE_LWT_OUT",
    "lwt_xmit": "BPF_PROG_TYPE_LWT_XMIT",
    "lwt_seg6local": "BPF_PROG_TYPE_LWT_SEG6LOCAL",
    "sk_lookup": "BPF_PROG_TYPE_SK_LOOKUP",
    "netfilter": "BPF_PROG_TYPE_NETFILTER",
    "struct_ops": "BPF_PROG_TYPE_STRUCT_OPS",
    "lsm": "BPF_PROG_TYPE_LSM",
    "lsm.s": "BPF_PROG_TYPE_LSM",
    "fentry": "BPF_PROG_TYPE_TRACING",
    "fentry.s": "BPF_PROG_TYPE_TRACING",
    "fexit": "BPF_PROG_TYPE_TRACING",
    "fexit.s": "BPF_PROG_TYPE_TRACING",
    "fmod_ret": "BPF_PROG_TYPE_TRACING",
    "fmod_ret.s": "BPF_PROG_TYPE_TRACING",
    "iter": "BPF_PROG_TYPE_TRACING",
    "iter.s": "BPF_PROG_TYPE_TRACING",
    "tp_btf": "BPF_PROG_TYPE_TRACING",
    "freplace": "BPF_PROG_TYPE_EXT",
    "freplace.s": "BPF_PROG_TYPE_EXT",
    "kprobe": "BPF_PROG_TYPE_KPROBE",
    "kretprobe": "BPF_PROG_TYPE_KPROBE",
    "kprobe.s": "BPF_PROG_TYPE_KPROBE",
    "kretprobe.s": "BPF_PROG_TYPE_KPROBE",
    "uprobe": "BPF_PROG_TYPE_KPROBE",
    "uretprobe": "BPF_PROG_TYPE_KPROBE",
    "uprobe.s": "BPF_PROG_TYPE_KPROBE",
    "uretprobe.s": "BPF_PROG_TYPE_KPROBE",
    "raw_tp": "BPF_PROG_TYPE_RAW_TRACEPOINT",
    "raw_tracepoint": "BPF_PROG_TYPE_RAW_TRACEPOINT",
    "raw_tp.w": "BPF_PROG_TYPE_RAW_TRACEPOINT_WRITABLE",
    "raw_tracepoint.w": "BPF_PROG_TYPE_RAW_TRACEPOINT_WRITABLE",
    "tracepoint": "BPF_PROG_TYPE_TRACEPOINT",
    "tracepoint.s": "BPF_PROG_TYPE_TRACEPOINT",
    "cgroup_skb": "BPF_PROG_TYPE_CGROUP_SKB",
    "cgroup/skb": "BPF_PROG_TYPE_CGROUP_SKB",
    "cgroup/sock": "BPF_PROG_TYPE_CGROUP_SOCK",
    "cgroup/sock_create": "BPF_PROG_TYPE_CGROUP_SOCK",
    "cgroup/sock_release": "BPF_PROG_TYPE_CGROUP_SOCK",
    "cgroup/dev": "BPF_PROG_TYPE_CGROUP_DEVICE",
    "cgroup/sysctl": "BPF_PROG_TYPE_CGROUP_SYSCTL",
    "cgroup/getsockopt": "BPF_PROG_TYPE_CGROUP_SOCKOPT",
    "cgroup/setsockopt": "BPF_PROG_TYPE_CGROUP_SOCKOPT",
    "cgroup/bind4": "BPF_PROG_TYPE_CGROUP_SOCK_ADDR",
    "cgroup/bind6": "BPF_PROG_TYPE_CGROUP_SOCK_ADDR",
    "cgroup/connect4": "BPF_PROG_TYPE_CGROUP_SOCK_ADDR",
    "cgroup/connect6": "BPF_PROG_TYPE_CGROUP_SOCK_ADDR",
    "cgroup/sendmsg4": "BPF_PROG_TYPE_CGROUP_SOCK_ADDR",
    "cgroup/sendmsg6": "BPF_PROG_TYPE_CGROUP_SOCK_ADDR",
    "cgroup/recvmsg4": "BPF_PROG_TYPE_CGROUP_SOCK_ADDR",
    "cgroup/recvmsg6": "BPF_PROG_TYPE_CGROUP_SOCK_ADDR",
    "cgroup/post_bind4": "BPF_PROG_TYPE_CGROUP_SOCK_ADDR",
    "cgroup/post_bind6": "BPF_PROG_TYPE_CGROUP_SOCK_ADDR",
    "cgroup/getpeername4": "BPF_PROG_TYPE_CGROUP_SOCK_ADDR",
    "cgroup/getpeername6": "BPF_PROG_TYPE_CGROUP_SOCK_ADDR",
    "cgroup/getsockname4": "BPF_PROG_TYPE_CGROUP_SOCK_ADDR",
    "cgroup/getsockname6": "BPF_PROG_TYPE_CGROUP_SOCK_ADDR",
}

SEC_RE = re.compile(r'SEC\s*\(\s*"([^"]+)"\s*\)')
MAP_DEF_RE = re.compile(
    r"struct\s*(?:[A-Za-z_]\w*\s*)?\{(?P<body>[^{}]*)\}\s*"
    r"(?P<name>[A-Za-z_]\w*)\s*SEC\s*\(\s*\"\.maps\"\s*\)",
    re.S,
)
MAP_TYPE_RE = re.compile(r"__uint\s*\(\s*type\s*,\s*([A-Za-z0-9_]+)\s*\)")
MAP_MAX_RE = re.compile(r"__uint\s*\(\s*max_entries\s*,\s*([^)]+?)\s*\)")


def safe_id(text: str) -> str:
    """Turn a section/symbol name into a stable file/id fragment."""
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", text).strip("_")
    return cleaned or "anon"


def prog_type_from_section(section: str | None) -> str | None:
    if not section:
        return None
    name = section.strip()
    if name.startswith("?"):
        name = name[1:]
    if name in SEC_PROG_TYPES:
        return SEC_PROG_TYPES[name]
    if "/" in name:
        root = name.split("/", 1)[0]
        if root in SEC_PROG_TYPES:
            return SEC_PROG_TYPES[root]
    return None


def extract_map_defs(source: str) -> list[dict[str, str]]:
    """Extract simple ``SEC(".maps")`` declarations from a prog source."""
    maps: list[dict[str, str]] = []
    for match in MAP_DEF_RE.finditer(source):
        body = match.group("body")
        entry = {"name": match.group("name")}
        type_match = MAP_TYPE_RE.search(body)
        if type_match:
            entry["type"] = type_match.group(1)
        max_match = MAP_MAX_RE.search(body)
        if max_match:
            entry["max_entries"] = max_match.group(1).strip()
        maps.append(entry)
    maps.sort(key=lambda item: item["name"])
    return maps


def mask_c_literals(text: str) -> str:
    """Blank string/char/comment contents while preserving offsets."""
    out = list(text)
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            end = n if end < 0 else end + 2
        elif ch == "/" and i + 1 < n and text[i + 1] == "/":
            end = text.find("\n", i + 2)
            end = n if end < 0 else end
        elif ch in ('"', "'"):
            quote = ch
            end = i + 1
            while end < n:
                if text[end] == "\\":
                    end += 2
                    continue
                if text[end] == quote:
                    end += 1
                    break
                end += 1
            end = min(end, n)
        else:
            i += 1
            continue
        for k in range(i, end):
            if out[k] != "\n":
                out[k] = " "
        i = end
    return "".join(out)


def prog_attrs(source: str, func: str) -> dict[str, object]:
    """Heuristically read SEC()/__success/__failure tags for one program.

    progs/*.c functions carry libbpf/btf attributes rather than the legacy
    ``.result = ACCEPT`` fragment fields.  test_loader defaults to expecting
    success unless ``__failure`` is present, so that is the fallback too.
    """
    default: dict[str, object] = {
        "section": None,
        "expected": "ACCEPT",
        "result_unpriv": None,
        "skip": False,
    }
    masked = mask_c_literals(source)
    match = re.search(
        rf"\b{re.escape(func)}\s*\([^;{{}}]*\)\s*\{{", masked
    )
    if not match:
        return default
    start = match.start()
    cut = max(masked.rfind("}", 0, start), masked.rfind(";", 0, start))
    prefix = source[cut + 1 : start]
    sections = SEC_RE.findall(prefix)
    section = sections[-1] if sections else None
    skip = bool(re.search(r"\b__skip\b|\b__skip_without_\w+\b", prefix))
    failure = bool(re.search(r"\b__failure\b", prefix))
    failure_unpriv = bool(re.search(r"\b__failure_unpriv\b", prefix))
    success_unpriv = bool(re.search(r"\b__success_unpriv\b", prefix))
    result_unpriv = (
        "REJECT" if failure_unpriv else ("ACCEPT" if success_unpriv else None)
    )
    return {
        "section": section,
        "expected": "REJECT" if failure else "ACCEPT",
        "result_unpriv": result_unpriv,
        "skip": skip,
    }


def parse_elf64(data: bytes) -> dict[str, object]:
    """Minimal ELF64 reader for clang ``-target bpf`` objects (stdlib only)."""
    if len(data) < 64 or data[:4] != b"\x7fELF":
        raise ValueError("not an ELF file")
    if data[4] != 2:
        raise ValueError("not an ELF64 file")
    endian = {1: "<", 2: ">"}.get(data[5])
    if endian is None:
        raise ValueError("unknown ELF byte order")
    shoff = struct.unpack_from(endian + "Q", data, 40)[0]
    shentsize = struct.unpack_from(endian + "H", data, 58)[0]
    shnum = struct.unpack_from(endian + "H", data, 60)[0]
    shstrndx = struct.unpack_from(endian + "H", data, 62)[0]
    if shnum == 0 or shentsize < 64 or shoff + shnum * shentsize > len(data):
        raise ValueError("invalid ELF section table")
    raw: list[dict[str, int]] = []
    for i in range(shnum):
        off = shoff + i * shentsize
        fields = struct.unpack_from(endian + "IIQQQQIIQQ", data, off)
        raw.append(
            {
                "name_off": fields[0],
                "type": fields[1],
                "flags": fields[2],
                "offset": fields[4],
                "size": fields[5],
                "link": fields[6],
                "info": fields[7],
                "entsize": fields[9],
            }
        )
    if shstrndx >= shnum:
        raise ValueError("invalid ELF section-name table index")

    def blob(index: int) -> bytes:
        sec = raw[index]
        if sec["offset"] + sec["size"] > len(data):
            raise ValueError("ELF section out of bounds")
        return data[sec["offset"] : sec["offset"] + sec["size"]]

    def cstr(table: bytes, offset: int) -> str:
        if offset >= len(table):
            return ""
        end = table.find(b"\0", offset)
        if end < 0:
            end = len(table)
        return table[offset:end].decode("utf-8", "replace")

    shstr = blob(shstrndx)
    sections: list[dict[str, object]] = []
    for i, sec in enumerate(raw):
        sec = dict(sec)
        sec["index"] = i
        sec["name"] = cstr(shstr, sec.pop("name_off"))
        sections.append(sec)

    symbols: list[dict[str, object]] = []
    symtab_index = None
    for sec in sections:
        if sec["type"] != 2:  # SHT_SYMTAB
            continue
        symtab_index = sec["index"]
        strtab_idx = sec["link"]
        if not isinstance(strtab_idx, int) or strtab_idx >= len(raw):
            break
        strtab = blob(strtab_idx)
        entsize = sec["entsize"] or 24
        if entsize < 24:
            entsize = 24
        body = blob(int(sec["index"]))
        for off in range(0, len(body) - 23, entsize):
            st_name, st_info, _st_other, st_shndx, st_value, st_size = (
                struct.unpack_from(endian + "IBBHQQ", body, off)
            )
            symbols.append(
                {
                    "name": cstr(strtab, st_name),
                    "type": st_info & 0xF,
                    "bind": st_info >> 4,
                    "shndx": st_shndx,
                    "value": st_value,
                    "size": st_size,
                }
            )
        break

    relocs: dict[int, set[str]] = {}
    for sec in sections:
        if sec["type"] not in (4, 9):  # SHT_RELA / SHT_REL
            continue
        target = sec["info"]
        entsize = sec["entsize"] or (24 if sec["type"] == 4 else 16)
        body = blob(int(sec["index"]))
        for off in range(0, len(body) - entsize + 1, entsize):
            r_info = struct.unpack_from(endian + "Q", body, off + 8)[0]
            sym_idx = r_info >> 32
            if symtab_index is None or sym_idx >= len(symbols):
                continue
            name = symbols[sym_idx]["name"]
            if name:
                relocs.setdefault(target, set()).add(name)
    return {"sections": sections, "symbols": symbols, "relocs": relocs}


def elf_programs(data: bytes) -> list[dict[str, object]]:
    """Return BPF program sections/symbols from a compiled BPF ELF."""
    try:
        elf = parse_elf64(data)
    except (ValueError, struct.error):
        return []
    sections = elf["sections"]
    symbols = elf["symbols"]
    relocs = elf["relocs"]
    assert isinstance(sections, list) and isinstance(symbols, list)
    assert isinstance(relocs, dict)
    programs: list[dict[str, object]] = []
    for sec in sections:
        name = str(sec["name"])
        # SHF_EXECINSTR; .text holds callable subprograms, not entry points.
        if not (int(sec["flags"]) & 0x4):
            continue
        if not name or name == ".text" or name.startswith("."):
            continue
        sec_idx = int(sec["index"])
        sec_offset = int(sec["offset"])
        sec_size = int(sec["size"])
        fixups = sorted(relocs.get(sec_idx, set()))
        funcs = [
            sym
            for sym in symbols
            if int(sym["shndx"]) == sec_idx
            and int(sym["type"]) == 2
            and int(sym["size"]) > 0
        ]
        funcs.sort(key=lambda s: (str(s["name"]), int(s["value"])))
        if funcs:
            for sym in funcs:
                value = int(sym["value"])
                size = int(sym["size"])
                start = sec_offset + value
                end = start + size
                if value + size > sec_size or end > len(data) or size % 8:
                    continue
                programs.append(
                    {
                        "name": str(sym["name"]),
                        "section": name,
                        "bytes": data[start:end],
                        "insn_cnt": size // 8,
                        "fixups": fixups,
                    }
                )
        elif sec_size > 0 and sec_size % 8 == 0 and sec_offset + sec_size <= len(data):
            programs.append(
                {
                    "name": safe_id(name),
                    "section": name,
                    "bytes": data[sec_offset : sec_offset + sec_size],
                    "insn_cnt": sec_size // 8,
                    "fixups": fixups,
                }
            )
    return programs


def target_arch() -> str:
    machine = os.environ.get("SELFTEST_ARCH") or os.uname().machine
    return {
        "x86_64": "x86",
        "amd64": "x86",
        "aarch64": "arm64",
        "riscv64": "riscv",
        "s390x": "s390",
        "ppc64le": "powerpc",
        "powerpc64le": "powerpc",
        "loongarch64": "loongarch",
    }.get(machine, machine)


def cc_sys_includes(cc: str) -> list[str]:
    """Ask clang for its host system include dirs (selftest Makefile trick)."""
    try:
        proc = subprocess.run(
            [cc, "-v", "-E", "-"],
            input="",
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    match = re.search(
        r"<\.\.\.> search starts here:\n(.*?)End of search list\.",
        proc.stderr,
        re.S,
    )
    if not match:
        return []
    flags: list[str] = []
    for line in match.group(1).splitlines():
        line = line.strip()
        if line:
            flags.extend(["-idirafter", line])
    return flags


def prog_compile_cmd(
    fragment: Path,
    tree: Path,
    bpf_dir: Path,
    cc: str,
    obj: Path,
    sys_includes: list[str] | None = None,
) -> list[str]:
    arch = target_arch()
    target = "bpfel" if sys.byteorder == "little" else "bpfeb"
    includes = [
        bpf_dir / "tools" / "include",
        bpf_dir,
        bpf_dir / "progs",
        bpf_dir / "include" / "uapi",
        bpf_dir / "libarena" / "include",
        tree / "tools" / "lib",
        tree / "tools" / "include",
        tree / "tools" / "include" / "uapi",
        tree / "tools" / "arch" / arch / "include",
        tree / "tools" / "arch" / arch / "include" / "uapi",
        tree / "usr" / "include",
    ]
    cmd = [
        cc,
        "-target",
        target,
        "-O2",
        "-g",
        "-mcpu=v3",
        f"-D__TARGET_ARCH_{arch}",
        "-DENABLE_ATOMICS_TESTS",
        "-std=gnu11",
        "-fno-strict-aliasing",
        "-fms-extensions",
        "-Wno-compare-distinct-pointer-types",
        "-Wno-microsoft-anon-tag",
        "-Wno-initializer-overrides",
    ]
    for inc in includes:
        cmd.extend(["-I", str(inc)])
    if sys_includes:
        cmd.extend(sys_includes)
    cmd.extend(["-c", str(fragment), "-o", str(obj)])
    return cmd


def extract_progs(
    tree: Path,
    out: Path,
    cc: str,
    progs_dir: Path | None = None,
) -> dict[str, object]:
    """Extract bytecode/metadata from selftests ``progs/*.c`` (opt-in)."""
    bpf_dir = tree / "tools" / "testing" / "selftests" / "bpf"
    pdir = progs_dir or (bpf_dir / "progs")
    programs_dir = out / "programs"
    programs_dir.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    if not pdir.is_dir():
        return {
            "rows": [],
            "fragments": 0,
            "skipped": 0,
            "compile_failures": 0,
            "errors": [f"progs dir missing: {pdir}"],
        }
    files = sorted(pdir.glob("*.c"))
    sys_includes = cc_sys_includes(cc) if files else []
    rows: list[dict[str, object]] = []
    skipped = 0
    compile_failures = 0
    used_ids: set[str] = set()
    with tempfile.TemporaryDirectory(prefix="rv-progs-") as tmp:
        obj = Path(tmp) / "prog.o"
        for frag in files:
            source = frag.read_text(errors="replace")
            maps = extract_map_defs(source)
            try:
                proc = subprocess.run(
                    prog_compile_cmd(frag, tree, bpf_dir, cc, obj, sys_includes),
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                compile_failures += 1
                skipped += 1
                errors.append(f"{frag.name}: {exc}")
                continue
            if proc.returncode != 0:
                compile_failures += 1
                skipped += 1
                detail = next(
                    (ln for ln in proc.stderr.splitlines() if "error:" in ln),
                    proc.stderr.strip().splitlines()[0]
                    if proc.stderr.strip()
                    else "compilation failed",
                )
                errors.append(f"{frag.name}: {detail[:200]}")
                continue
            try:
                data = obj.read_bytes()
            except OSError as exc:
                compile_failures += 1
                skipped += 1
                errors.append(f"{frag.name}: cannot read object: {exc}")
                continue
            progs = elf_programs(data)
            if not progs:
                skipped += 1
                errors.append(f"{frag.name}: no BPF program sections")
                continue
            for prog in progs:
                attrs = prog_attrs(source, str(prog["name"]))
                if attrs["skip"]:
                    skipped += 1
                    continue
                section = attrs["section"] or prog["section"]
                section = str(section)
                base = f"progs_{safe_id(frag.stem)}__{safe_id(str(prog['name']))}"
                pid = base
                suffix = 2
                while pid in used_ids:
                    pid = f"{base}__{suffix}"
                    suffix += 1
                used_ids.add(pid)
                (programs_dir / f"{pid}.bin").write_bytes(prog["bytes"])
                rows.append(
                    {
                        "id": pid,
                        "name": str(prog["name"]),
                        "file": frag.name,
                        "expected": attrs["expected"],
                        "errstr": None,
                        "errstr_unpriv": None,
                        "result_unpriv": attrs["result_unpriv"],
                        "prog_type": prog_type_from_section(section),
                        "insn_cnt": int(prog["insn_cnt"]),
                        "fixups": prog["fixups"],
                        "section": section,
                        "maps": maps,
                    }
                )
    return {
        "rows": rows,
        "fragments": len(files),
        "skipped": skipped,
        "compile_failures": compile_failures,
        "errors": errors,
    }


def extract(
    tree: Path,
    out: Path,
    cc: str,
    include_progs: bool = False,
    progs_dir: Path | None = None,
) -> dict[str, object]:
    """Extract the corpus and return the catalog facts for the lock file."""
    bpf_dir = tree / "tools/testing/selftests/bpf"
    verifier_dir = bpf_dir / "verifier"
    programs = out / "programs"
    programs.mkdir(parents=True, exist_ok=True)

    fragments = sorted(verifier_dir.glob("*.c"))
    if not fragments:
        raise SystemExit(f"no fragments under {verifier_dir}")

    blocks_by_frag: dict[Path, list[str]] = {}
    all_exprs: set[str] = set()
    for frag in fragments:
        body = strip_comments(preprocess(frag, tree, bpf_dir, cc))
        blocks = split_tests(body)
        blocks_by_frag[frag] = blocks
        for block in blocks:
            for fields in field_exprs(insn_section(block)):
                all_exprs.update(fields.values())
    values = resolve_constants(tree, all_exprs, cc)

    manifest = out / "manifest.jsonl"
    total = 0
    skipped = 0
    catalog: list[str] = []
    verifier_programs = 0
    progs_facts: dict[str, object] | None = None
    with manifest.open("w") as mf:
        for frag in fragments:
            for n, block in enumerate(blocks_by_frag[frag]):
                # a macro left unexpanded (e.g. BPF_DIRECT_PKT_R2, defined
                # in test_verifier.c rather than a header) would silently
                # drop instructions - skip the whole case instead
                section = insn_section(block)
                residual = INSN_RE.sub("", section)
                unresolved = re.search(r"\bBPF_[A-Z0-9_]+\b", residual)
                fields_list = field_exprs(section)
                result = scalar_field(block, "result") or ""
                if unresolved or not fields_list or result not in (
                    "ACCEPT",
                    "REJECT",
                    "VERBOSE_ACCEPT",
                ):
                    skipped += 1
                    continue
                name = string_field(block, "name") or f"{frag.stem}-{n}"
                data = b"".join(
                    encode(
                        values.get(f.get("code", "0"), 0),
                        values.get(f.get("dst_reg", "0"), 0),
                        values.get(f.get("src_reg", "0"), 0),
                        values.get(f.get("off", "0"), 0),
                        values.get(f.get("imm", "0"), 0),
                    )
                    for f in fields_list
                )
                stem = f"{frag.stem}__{n:03d}"
                (programs / f"{stem}.bin").write_bytes(data)
                expected = (
                    "ACCEPT" if result in ("ACCEPT", "VERBOSE_ACCEPT") else "REJECT"
                )
                mf.write(
                    json.dumps(
                        {
                            "id": stem,
                            "name": name,
                            "file": frag.name,
                            "expected": expected,
                            "errstr": string_field(block, "errstr"),
                            "errstr_unpriv": string_field(block, "errstr_unpriv"),
                            "result_unpriv": scalar_field(block, "result_unpriv"),
                            "prog_type": scalar_field(block, "prog_type"),
                            "insn_cnt": len(fields_list),
                            "fixups": sorted(
                                set(
                                    re.findall(
                                        r"\.(fixup_map_\w+|kfunc_call|btf_ctx_access)",
                                        block,
                                    )
                                )
                            ),
                        }
                    )
                    + "\n"
                )
                catalog.append(f"{stem}\t{name}\t{expected}")
                total += 1
                verifier_programs += 1

        if include_progs:
            progs_facts = extract_progs(tree, out, cc, progs_dir)
            for row in progs_facts["rows"]:
                mf.write(json.dumps(row) + "\n")
                catalog.append(
                    f"{row['id']}\t{row['name']}\t{row['expected']}"
                )
                total += 1
            skipped += int(progs_facts["skipped"])

    catalog_sha = hashlib.sha256(
        "\n".join(sorted(catalog)).encode() + b"\n"
    ).hexdigest()
    fragment_count = len(fragments)
    if progs_facts is not None:
        fragment_count += int(progs_facts["fragments"])
    facts: dict[str, object] = {
        "fragments": fragment_count,
        "programs": total,
        "skipped": skipped,
        "catalog_sha256": catalog_sha,
    }
    if progs_facts is not None:
        facts.update(
            {
                "verifier_fragments": len(fragments),
                "verifier_programs": verifier_programs,
                "progs_fragments": int(progs_facts["fragments"]),
                "progs_programs": len(progs_facts["rows"]),
                "progs_compile_failures": int(progs_facts["compile_failures"]),
                "progs_errors": progs_facts["errors"],
            }
        )
    return facts


def read_lock(path: Path) -> dict[str, object]:
    return json.loads(path.read_text())


def write_lock(path: Path, facts: dict[str, object], commit: str) -> None:
    lock = {
        "kernel_commit": commit,
        "fragments": facts["fragments"],
        "programs": facts["programs"],
        "skipped": facts["skipped"],
        "catalog_sha256": facts["catalog_sha256"],
    }
    path.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")


def check_lock(path: Path, facts: dict[str, object]) -> list[str]:
    lock = read_lock(path)
    problems = []
    for key in ("fragments", "programs", "skipped", "catalog_sha256"):
        if lock.get(key) != facts[key]:
            problems.append(f"{key}: lock={lock.get(key)!r} extracted={facts[key]!r}")
    return problems


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tree", required=True, help="kernel tree")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--cc", default=os.environ.get("CC", "clang"))
    ap.add_argument("--lock", type=Path, default=LOCK_PATH)
    ap.add_argument(
        "--check-lock",
        action="store_true",
        help="compare the extraction against the lock file and exit 1 on drift",
    )
    ap.add_argument(
        "--write-lock",
        action="store_true",
        help="rewrite the lock file from this extraction (needs --commit)",
    )
    ap.add_argument("--commit", default="", help="kernel commit for --write-lock")
    ap.add_argument(
        "--include-progs",
        action="store_true",
        help="also extract bytecode/metadata from selftests progs/*.c (opt-in)",
    )
    ap.add_argument(
        "--progs-dir",
        type=Path,
        default=None,
        help="alternate progs/ directory (requires --include-progs)",
    )
    return ap


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.progs_dir is not None and not args.include_progs:
        ap.error("--progs-dir requires --include-progs")
    return args


def main() -> int:
    args = parse_args()

    tree = Path(args.tree).resolve()
    out = Path(args.out).resolve()
    progs_dir = Path(args.progs_dir).resolve() if args.progs_dir else None
    facts = extract(
        tree,
        out,
        args.cc,
        include_progs=args.include_progs,
        progs_dir=progs_dir,
    )
    print(
        f"extracted {facts['programs']} programs from {facts['fragments']} "
        f"fragments ({facts['skipped']} skipped) -> {out}"
    )
    if args.include_progs:
        print(
            f"progs: {facts['progs_fragments']} files, "
            f"{facts['progs_programs']} programs, "
            f"{facts['progs_compile_failures']} compile failures"
        )
        errors = facts.get("progs_errors") or []
        for error in list(errors)[:5]:
            print(f"  skipped: {error}", file=sys.stderr)
        if len(errors) > 5:
            print(
                f"  ... and {len(errors) - 5} more skipped progs",
                file=sys.stderr,
            )

    if args.write_lock:
        if not args.commit:
            ap.error("--write-lock requires --commit <sha>")
        write_lock(args.lock, facts, args.commit)
        print(f"wrote lock {args.lock} (commit {args.commit})")
        return 0

    if args.check_lock:
        if not args.lock.exists():
            print(f"lock file missing: {args.lock}", file=sys.stderr)
            return 1
        problems = check_lock(args.lock, facts)
        if problems:
            print("corpus lock drift:", file=sys.stderr)
            for problem in problems:
                print(f"  {problem}", file=sys.stderr)
            return 1
        print(f"corpus lock ok ({args.lock})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
