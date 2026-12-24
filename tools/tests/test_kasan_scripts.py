"""Dry-run and safety tests for the KASAN helper scripts."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = TOOLS / "build-kasan-kernel.sh"
GUEST_SCRIPT = TOOLS / "kasan-guest.sh"


def clean_env(**overrides: str) -> dict[str, str]:
    env = os.environ.copy()
    for key in (
        "KERNEL_TREE",
        "KASAN_KERNEL_OUT",
        "KASAN_KERNEL_IMG",
        "KASAN_QEMU_PID_FILE",
        "KASAN_SERIAL_LOG",
        "DRY_RUN",
    ):
        env.pop(key, None)
    env.update(overrides)
    return env


class ScriptSyntaxTests(unittest.TestCase):
    def test_bash_syntax(self) -> None:
        for script in (BUILD_SCRIPT, GUEST_SCRIPT):
            proc = subprocess.run(
                ["bash", "-n", str(script)], capture_output=True, text=True, check=False
            )
            self.assertEqual(proc.returncode, 0, f"{script}: {proc.stderr}")

    def test_scripts_are_executable(self) -> None:
        self.assertTrue(os.access(BUILD_SCRIPT, os.X_OK))
        self.assertTrue(os.access(GUEST_SCRIPT, os.X_OK))


class BuildKasanKernelTests(unittest.TestCase):
    def test_dry_run_prints_build_pipeline_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree = root / "kernel-tree"
            tree.mkdir()
            out = root / "build-out"
            proc = subprocess.run(
                [
                    str(BUILD_SCRIPT),
                    "--tree",
                    str(tree),
                    "--out",
                    str(out),
                    "--jobs",
                    "2",
                ],
                capture_output=True,
                text=True,
                env=clean_env(DRY_RUN="1"),
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("mkdir -p", proc.stdout)
            self.assertIn("defconfig", proc.stdout)
            self.assertIn("merge_config.sh", proc.stdout)
            self.assertIn("olddefconfig", proc.stdout)
            self.assertIn("-j2 bzImage", proc.stdout)
            self.assertIn("dry-run", proc.stdout)
            self.assertFalse(out.exists())

    def test_env_defaults_for_tree_and_out(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree = root / "kernel-tree"
            tree.mkdir()
            out = root / "env-out"
            proc = subprocess.run(
                [str(BUILD_SCRIPT)],
                capture_output=True,
                text=True,
                env=clean_env(
                    DRY_RUN="1", KERNEL_TREE=str(tree), KASAN_KERNEL_OUT=str(out)
                ),
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn(str(tree), proc.stdout)
            self.assertIn(str(out), proc.stdout)

    def test_requires_tree(self) -> None:
        proc = subprocess.run(
            [str(BUILD_SCRIPT)],
            capture_output=True,
            text=True,
            env=clean_env(DRY_RUN="1"),
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("missing kernel tree", proc.stderr)

    def test_refuses_lab_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree = root / "lab" / "kernel-tree"
            tree.mkdir(parents=True)
            out = root / "out"
            proc = subprocess.run(
                [str(BUILD_SCRIPT), "--tree", str(tree), "--out", str(out)],
                capture_output=True,
                text=True,
                env=clean_env(DRY_RUN="1"),
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("refusing to touch lab/", proc.stderr)
            self.assertFalse(out.exists())


class KasanGuestTests(unittest.TestCase):
    def test_dry_run_prints_qemu_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kernel = root / "bzImage-kasan"
            kernel.write_bytes(b"fake kernel")
            rootfs = root / "rootfs.cpio.gz"
            rootfs.write_bytes(b"fake rootfs")
            share = root / "share"
            share.mkdir()
            log = root / "serial.log"
            pid_file = root / "kasan.pid"
            proc = subprocess.run(
                [
                    str(GUEST_SCRIPT),
                    "--kernel",
                    str(kernel),
                    "--rootfs",
                    str(rootfs),
                    "--share",
                    str(share),
                    "--log",
                    str(log),
                ],
                capture_output=True,
                text=True,
                env=clean_env(
                    DRY_RUN="1",
                    QEMU_BIN="qemu-system-x86_64",
                    KASAN_QEMU_PID_FILE=str(pid_file),
                ),
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("[dry-run]", proc.stdout)
            self.assertIn(f"-kernel {kernel}", proc.stdout)
            self.assertIn(f"-initrd {rootfs}", proc.stdout)
            self.assertIn(f"-serial file:{log}", proc.stdout)
            self.assertIn("mount_tag=host", proc.stdout)
            self.assertFalse(log.exists())
            self.assertFalse(pid_file.exists())

    def test_stop_dry_run_leaves_pid_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "kasan.pid"
            pid_file.write_text("1234\n")
            proc = subprocess.run(
                [str(GUEST_SCRIPT), "--stop"],
                capture_output=True,
                text=True,
                env=clean_env(
                    DRY_RUN="1", KASAN_QEMU_PID_FILE=str(pid_file)
                ),
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("[dry-run] kill 1234", proc.stdout)
            self.assertTrue(pid_file.exists())

    def test_refuses_lab_kernel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kernel = root / "lab" / "bzImage-kasan"
            kernel.parent.mkdir(parents=True)
            kernel.write_bytes(b"fake")
            rootfs = root / "rootfs.cpio.gz"
            rootfs.write_bytes(b"fake")
            share = root / "share"
            share.mkdir()
            proc = subprocess.run(
                [
                    str(GUEST_SCRIPT),
                    "--kernel",
                    str(kernel),
                    "--rootfs",
                    str(rootfs),
                    "--share",
                    str(share),
                ],
                capture_output=True,
                text=True,
                env=clean_env(DRY_RUN="1"),
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("refusing to touch lab/", proc.stderr)


if __name__ == "__main__":
    unittest.main()
