"""Focused tests for the engine install the root setup.py ships: install_unpacked() and rollback_engine() (#670).

This checkout keeps the upstream tracked source in engine/ (src, include, cmake, third_party/ggml, ...) and, beside it,
the runtime an archive carries (strata, its libraries, BUILD.json, licenses/).  These tests build that mixed tree in a
temporary ROOT, install realistic Linux, Windows, HIP, feed and macOS archive entries, and pin that every tracked
source file stays byte-identical across an install, a rollback and a failure, and that ROOT and engine/ stay where they
are.  An archive that carries a tracked-source or setup-control name, or a .previous that already holds source, is
refused before any engine entry moves.  Disposing of the package that was refused is the caller's job, by that
caller's own contract: a download setup keeps is deleted so the next run fetches it again, a --prebuilt folder's own
archive is never touched, and a feed package is named where it stays.

The file's old name is historical: it used to hold a speculative installed/ layout migration, and that plan is gone.
Nothing here tests or assumes such a move, and no test writes into the checkout.

    python3 -m unittest tools.test_setup_installed_layout
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import shutil
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]

# This checkout has two installers with two strata_control packages: root setup.py (this file's subject) and
# terminal/setup.py (terminal/tests/terminal/test_fork_layout_move_guard.py's).  A shared pytest process keeps one
# "setup" and one "strata_control" in sys.modules, so this file loads its setup.py by path under a name of its own and
# runs each test with this checkout's strata_control in place, restoring whatever another test module had afterwards.
CONTROL = "strata_control"


def _control_modules() -> dict[str, object]:
    return {name: module for name, module in sys.modules.items()
            if name == CONTROL or name.startswith(CONTROL + ".")}


def _put_control(modules: dict[str, object]) -> None:
    for name in _control_modules():
        del sys.modules[name]
    sys.modules.update(modules)


def _load_root_setup():
    before = _control_modules()
    path = list(sys.path)
    sys.path.insert(0, str(ROOT))
    try:
        _put_control({})
        import strata_control  # noqa: F401  # this checkout's, because ROOT is first on sys.path
        spec = importlib.util.spec_from_file_location("strata_root_setup_under_test", ROOT / "setup.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[spec.name]
            raise
        return module, _control_modules()
    finally:
        _put_control(before)
        sys.path[:] = path


setup, _ROOT_CONTROL = _load_root_setup()


@contextlib.contextmanager
def root_control():
    """This checkout's strata_control while a test runs, then the one that was there (another test module's)."""
    before = _control_modules()
    _put_control(_ROOT_CONTROL)
    try:
        yield
    finally:
        _put_control(before)


PREV = setup.PREVIOUS_ENGINE
REAL_ENGINE = ROOT / "engine"

# The tracked source a shipped package does not carry: every one of these is real in this checkout.
SOURCE_FILES = {
    "CMakeLists.txt": b"project(strata VERSION 0.2.99 LANGUAGES CXX)\n",
    "CMakePresets.json": b'{"version": 6, "configurePresets": []}\n',
    "src/main.cpp": b"int main() { return 0; }\n",
    "src/core/engine.cpp": b"// engine\n",
    "src/nemochonk/pack/table.bin": bytes(range(64)),
    "include/strata/core/engine.hpp": b"#pragma once\n",
    "include/strata/platform/cuda.hpp": b"#pragma once\n",
    "cmake/backends/cuda.cmake": b"set(STRATA_CUDA ON)\n",
    "cmake/strata-config.cmake.in": b"@PACKAGE_INIT@\n",
    "third_party/ggml/ggml.c": b"/* ggml */\n",
    "third_party/ggml/include/ggml.h": b"#pragma once\n",
    "metal/strata.metal": b"// metal\n",
    "sycl/kernels.cpp": b"// sycl\n",
    "bench/micro/bench.cpp": b"// bench\n",
    "tests/CMakeLists.txt": b"add_test(NAME smoke COMMAND strata)\n",
    "spark/build_engine.sh": b"#!/bin/sh\n",
}

# The entries ENGINE_SOURCES names, plus the other source folders this checkout tracks beside them.
SOURCE_ENTRIES = ("CMakeLists.txt", "CMakePresets.json", "src", "include", "cmake", "third_party/ggml",
                  "metal", "sycl", "bench", "tests", "spark")

def put(base: Path, files: dict[str, bytes]) -> None:
    for rel, data in files.items():
        path = base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def snapshot(path: Path) -> dict[str, str]:
    """Every file below path with its SHA-256; a directory is a key with an empty digest."""
    if path.is_file():
        return {"": hashlib.sha256(path.read_bytes()).hexdigest()}
    return {p.relative_to(path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else ""
            for p in sorted(path.rglob("*"))}


def state_without_scratch(eng: Path) -> dict[str, str]:
    """The engine and its .previous without the caller's _unpack scratch folder."""
    return {rel: digest for rel, digest in snapshot(eng).items()
            if rel != "_unpack" and not rel.startswith("_unpack/")}


def source_state(eng: Path) -> dict[str, dict[str, str]]:
    return {entry: snapshot(eng / entry) for entry in SOURCE_ENTRIES}


def build_json(version: str, backend: str) -> bytes:
    return json.dumps({"version": version, "backend": backend, "source": "prebuilt", "archs": [86]},
                      indent=1).encode() + b"\n"


def component_manifest(version: str, platform: str, backend: str, entrypoint: str,
                       files: dict[str, bytes]) -> bytes:
    """The engine-component.json a signed feed package carries beside its runtime files (schema 2)."""
    return json.dumps({
        "schema_version": 2, "id": "strata-engine", "name": "strata-engine", "version": version,
        "platform": platform, "backend": backend, "archs": ["sm_86"], "min_driver": {"nvidia": "580.65"},
        "build_id": "test-build", "entrypoint": entrypoint,
        "files": [{"path": rel, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
                  for rel, data in files.items()],
        "signature": None,
    }, indent=1).encode() + b"\n"


def linux_files(version: str = "0.2.99") -> dict[str, bytes]:
    return {
        "strata": b"\x7fELF strata " + version.encode() + b"\n",
        "strata-vision": b"\x7fELF strata-vision " + version.encode() + b"\n",
        "strata-dsv41": b"\x7fELF strata-dsv41\n",
        "libstrata_kq.so": b"\x7fELF kq " + version.encode() + b"\n",
        "libcudart.so.12": b"\x7fELF cudart\n",
        "libcublas.so.12": b"\x7fELF cublas\n",
        "libcublasLt.so.12": b"\x7fELF cublasLt\n",
        "SYSTEM-LIBS.txt": b"glibc 2.28\n",
        "LICENSE": b"Apache License 2.0\n",
        "licenses/zlib.txt": b"zlib licence " + version.encode() + b"\n",
        "BUILD.json": build_json(version, "cuda"),
    }


def linux_archive(folder: Path, version: str = "0.2.99") -> dict[str, bytes]:
    files = linux_files(version)
    put(folder, files)
    return files


def feed_archive(folder: Path, version: str = "0.2.99") -> dict[str, bytes]:
    """A signed-feed package: the Linux runtime plus the engine-component.json manifest it is verified by."""
    files = linux_archive(folder, version)
    files["engine-component.json"] = component_manifest(version, "linux-x86_64", "cuda", "strata", files)
    put(folder, {"engine-component.json": files["engine-component.json"]})
    return files


def windows_archive(folder: Path, version: str = "0.2.99") -> dict[str, bytes]:
    files = {
        "strata.exe": b"MZ strata " + version.encode() + b"\n",
        "strata-vision.exe": b"MZ strata-vision " + version.encode() + b"\n",
        "strata-vision-hip.exe": b"MZ strata-vision-hip\n",
        "strata_kq.dll": b"MZ kq " + version.encode() + b"\n",
        "cudart64_12.dll": b"MZ cudart\n",
        "cublas64_12.dll": b"MZ cublas\n",
        "cublasLt64_12.dll": b"MZ cublasLt\n",
        "BUILD.json": build_json(version, "cuda"),
        "LICENSE.txt": b"Apache License 2.0\n",
        "licenses/zlib.txt": b"zlib licence " + version.encode() + b"\n",
    }
    put(folder, files)
    return files


def windows_hip_archive(folder: Path, version: str = "0.2.99") -> dict[str, bytes]:
    """The Windows AMD package: rocm/bin payload, the device program, and the feed manifest."""
    files = {
        "strata.exe": b"MZ strata " + version.encode() + b"\n",
        "strata-device.exe": b"MZ strata-device\n",
        "strata-vision-hip.exe": b"MZ strata-vision-hip\n",
        "strata_kq.dll": b"MZ kq " + version.encode() + b"\n",
        "amdhip64.dll": b"MZ amdhip64\n",
        "rocblas.dll": b"MZ rocblas\n",
        "rocm/bin/amdhip64.dll": b"MZ rocm amdhip64\n",
        "rocm/bin/rocblas/library/TensileLibrary.dat": b"rocblas kernels " + version.encode() + b"\n",
        "rocm/bin/hipblaslt/library/TensileLibrary.dat": b"hipblaslt kernels " + version.encode() + b"\n",
        "rocm/.kpack/blas_lib_gfx1103.kpack": b"kpack " + version.encode() + b"\n",
        "rocm/licenses/rocm.txt": b"ROCm licence\n",
        "BUILD.json": build_json(version, "hip"),
    }
    files["engine-component.json"] = component_manifest(version, "windows-x86_64", "hip", "strata.exe", files)
    put(folder, files)
    return files


def hip_archive(folder: Path, version: str = "0.2.99") -> dict[str, bytes]:
    files = {
        "strata": b"\x7fELF strata " + version.encode() + b"\n",
        "strata-vision": b"\x7fELF strata-vision\n",
        "strata-vision-hip": b"\x7fELF strata-vision-hip\n",
        "libamdhip64.so.7": b"\x7fELF amdhip64\n",
        "librocblas.so.5": b"\x7fELF rocblas\n",
        "rocblas/library/TensileLibrary.dat": b"rocblas kernels " + version.encode() + b"\n",
        "hipblaslt/library/TensileLibrary.dat": b"hipblaslt kernels " + version.encode() + b"\n",
        "strata-split-2-amd": b"\x7fELF split 2\n",
        "strata-split-3-amd": b"\x7fELF split 3\n",
        "strata-split-4-amd": b"\x7fELF split 4\n",
        "tuning/gfx1103/tuning.txt": b"gfx1103 tuning\n",
        "kpack/blas_lib_gfx1103.kpack": b"kpack " + version.encode() + b"\n",
        "BUILD.json": build_json(version, "hip"),
        "licenses/rocm.txt": b"ROCm licence\n",
    }
    put(folder, files)
    return files


def macos_files(version: str = "0.2.99") -> dict[str, bytes]:
    return {
        "strata": b"\xcf\xfa\xed\xfe strata " + version.encode() + b"\n",
        "strata-vision": b"\xcf\xfa\xed\xfe strata-vision\n",
        "libstrata.dylib": b"\xcf\xfa\xed\xfe dylib\n",
        "strata.metallib": b"metallib " + version.encode() + b"\n",
        "BUILD.json": build_json(version, "metal"),
        "LICENSE": b"Apache License 2.0\n",
    }


def macos_archive(folder: Path, version: str = "0.2.99") -> dict[str, bytes]:
    files = macos_files(version)
    put(folder, files)
    return files


def live_layout():
    """The live checkout's engine layout, so a test that broke its sandbox is visible instead of silent."""
    if not REAL_ENGINE.is_dir():
        return None
    return (sorted(p.name for p in REAL_ENGINE.iterdir()),
            (REAL_ENGINE / PREV).exists(), (REAL_ENGINE / "_unpack").exists())


_LIVE = None


def setUpModule():
    global _LIVE
    _LIVE = live_layout()


def tearDownModule():
    after = live_layout()
    if after != _LIVE:
        raise AssertionError(f"these tests changed the live checkout's engine layout: {_LIVE} -> {after}")


class EngineTree(unittest.TestCase):
    """A ROOT with the tracked source in engine/, patched into setup for the duration of the test."""

    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(root_control())
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.root = Path(holder.name)
        self.eng = self.root / "engine"
        self.unpack = self.eng / "_unpack"
        put(self.eng, SOURCE_FILES)
        patcher = mock.patch.object(setup, "ROOT", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.assertIs(setup.ROOT, self.root)
        self.assertEqual(setup.engine_dir(), self.eng)
        self.assertTrue(self.eng.resolve().is_relative_to(self.root.resolve()))

    def install(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            setup.install_unpacked(self.unpack, self.eng)

    def rollback(self) -> int:
        with contextlib.redirect_stdout(io.StringIO()):
            return setup.rollback_engine()

    def assert_files(self, folder: Path, files: dict[str, bytes]) -> None:
        for rel, data in files.items():
            self.assertEqual((folder / rel).read_bytes(), data, rel)

    def assert_root_unchanged(self) -> None:
        self.assertIs(setup.ROOT, self.root)
        self.assertEqual(setup.engine_dir(), self.eng)
        self.assertTrue(self.eng.resolve().is_relative_to(self.root.resolve()))
        self.assertFalse(self.eng.is_symlink())


class ShippedArchives(EngineTree):
    def test_a_linux_archive_installs_around_the_tracked_source(self):
        before = source_state(self.eng)
        archived = linux_archive(self.unpack)
        self.install()
        self.assert_files(self.eng, archived)
        self.assertEqual(source_state(self.eng), before)
        self.assertFalse((self.eng / PREV).exists())          # a first install keeps nothing
        self.assertEqual(list(self.unpack.iterdir()), [])     # get_prebuilt removes the unpack folder itself
        self.assert_root_unchanged()

    def test_a_windows_archive_installs_around_the_tracked_source(self):
        before = source_state(self.eng)
        archived = windows_archive(self.unpack)
        self.install()
        self.assert_files(self.eng, archived)
        self.assertEqual(source_state(self.eng), before)
        self.assert_root_unchanged()

    def test_a_hip_archive_with_nested_folders_installs_around_the_tracked_source(self):
        before = source_state(self.eng)
        archived = hip_archive(self.unpack)
        self.install()
        self.assert_files(self.eng, archived)
        self.assertTrue((self.eng / "rocblas" / "library" / "TensileLibrary.dat").is_file())
        self.assertEqual(source_state(self.eng), before)
        self.assert_root_unchanged()

    def test_a_macos_archive_installs_around_the_tracked_source(self):
        before = source_state(self.eng)
        archived = macos_archive(self.unpack)
        self.install()
        self.assert_files(self.eng, archived)
        self.assertEqual(source_state(self.eng), before)
        self.assert_root_unchanged()

    def test_a_feed_package_and_its_manifest_install_around_the_tracked_source(self):
        before = source_state(self.eng)
        archived = feed_archive(self.unpack)
        self.install()
        self.assert_files(self.eng, archived)
        self.assertTrue((self.eng / "engine-component.json").is_file())
        self.assertEqual(source_state(self.eng), before)
        self.assert_root_unchanged()

    def test_a_windows_hip_archive_with_rocm_and_the_device_program_installs(self):
        before = source_state(self.eng)
        archived = windows_hip_archive(self.unpack)
        self.install()
        self.assert_files(self.eng, archived)
        self.assertTrue((self.eng / "rocm" / "bin" / "rocblas" / "library" / "TensileLibrary.dat").is_file())
        self.assertTrue((self.eng / "strata-device.exe").is_file())
        self.assertEqual(source_state(self.eng), before)
        self.assert_root_unchanged()


class UpdateAndRollback(EngineTree):
    def test_an_update_keeps_one_generation_and_rollback_leaves_the_source_alone(self):
        before = source_state(self.eng)
        old = linux_archive(self.eng, "1.0.0")
        new = linux_archive(self.unpack, "2.0.0")
        self.install()
        self.assert_files(self.eng, new)
        self.assert_files(self.eng / PREV, old)
        self.assertEqual(source_state(self.eng), before)
        self.assertEqual(setup.engine_version_of(self.eng), "2.0.0")

        self.assertEqual(self.rollback(), 0)
        self.assert_files(self.eng, old)
        self.assert_files(self.eng / PREV, new)
        self.assertEqual(source_state(self.eng), before)
        self.assertEqual(setup.engine_version_of(self.eng), "1.0.0")

        self.assertEqual(self.rollback(), 0)                  # and forward again
        self.assert_files(self.eng, new)
        self.assert_files(self.eng / PREV, old)
        self.assertEqual(source_state(self.eng), before)
        self.assert_root_unchanged()

    def test_install_and_rollback_do_not_rename_root_or_the_engine_folder(self):
        inode = self.eng.stat().st_ino
        linux_archive(self.eng, "1.0.0")
        linux_archive(self.unpack, "2.0.0")
        self.install()
        self.assertEqual(self.rollback(), 0)
        self.assert_root_unchanged()
        self.assertEqual(self.eng.stat().st_ino, inode)
        self.assertTrue((self.eng / "src" / "main.cpp").is_file())


class FailedInstall(EngineTree):
    def test_a_failure_placing_the_new_engine_restores_the_old_one_and_the_source(self):
        before = source_state(self.eng)
        old = linux_archive(self.eng, "1.0.0")
        linux_archive(self.unpack, "2.0.0")
        real = Path.replace
        calls = []

        def flaky(path, target):
            calls.append(path.name)
            if len(calls) == 2:
                raise PermissionError("held open")
            return real(path, target)

        with mock.patch.object(Path, "replace", flaky), self.assertRaises(OSError):
            self.install()
        self.assertGreaterEqual(len(calls), 2)
        self.assert_files(self.eng, old)
        self.assertEqual(source_state(self.eng), before)
        self.assertFalse((self.eng / PREV).exists())
        self.assertFalse((self.eng / ".swap").exists())

    def test_a_failure_moving_the_old_engine_aside_restores_it_and_the_source(self):
        before = source_state(self.eng)
        old = linux_archive(self.eng, "1.0.0")
        linux_archive(self.unpack, "2.0.0")
        real = setup.shutil.move
        calls = []

        def flaky(src, dst, *a, **k):
            calls.append(str(src))
            if len(calls) == 2:
                raise PermissionError("busy")
            return real(src, dst, *a, **k)

        with mock.patch.object(setup.shutil, "move", flaky), self.assertRaises(OSError):
            self.install()
        self.assertGreaterEqual(len(calls), 2)
        self.assert_files(self.eng, old)
        self.assertEqual(source_state(self.eng), before)
        self.assertFalse((self.eng / PREV).exists())
        self.assertFalse((self.eng / ".swap").exists())


class RefusedEntries(EngineTree):
    """install_unpacked() refuses, before it moves any engine entry, an archive entry named like the tracked source or
    like setup's own control entries, and never deletes a .previous that holds source."""

    def setUp(self):
        super().setUp()
        linux_archive(self.eng, "1.0.0")                  # the engine that is installed now
        put(self.eng / PREV, {"strata": b"the earlier engine\n", "BUILD.json": build_json("0.9.0", "cuda")})

    def refused(self, archive: dict[str, bytes], **patched) -> str:
        shutil.rmtree(self.unpack, ignore_errors=True)
        put(self.unpack, archive)
        before, unpacked = snapshot(self.eng), snapshot(self.unpack)
        with contextlib.ExitStack() as stack:
            for name, value in patched.items():
                stack.enter_context(mock.patch.object(setup, name, value))
            with self.assertRaises(RuntimeError) as caught:
                self.install()
        self.assertEqual(snapshot(self.eng), before)      # the installed engine and .previous included
        self.assertEqual(snapshot(self.unpack), unpacked)
        self.assertFalse((self.eng / ".swap").exists())
        self.assert_root_unchanged()
        return str(caught.exception)

    def test_every_tracked_source_name_is_refused_as_a_directory(self):
        for name in sorted(setup.ENGINE_SOURCE_ENTRIES):
            with self.subTest(name=name):
                self.assertIn(name, self.refused({f"{name}/from-the-archive.txt": b"the archive's own file\n"}))

    def test_every_tracked_source_name_is_refused_as_a_file(self):
        for name in sorted(setup.ENGINE_SOURCE_ENTRIES):
            with self.subTest(name=name):
                self.refused({name: b"the archive's own file\n"})

    def test_setup_control_names_are_refused(self):
        for name in (PREV, "_unpack", ".swap", "BUILD.json.prev"):
            with self.subTest(name=name):
                self.assertIn(name, self.refused({f"{name}/from-the-archive.txt": b"the archive's own file\n"}))

    def test_the_refusal_names_the_entry_and_how_to_recover(self):
        message = self.refused({"src/from-the-archive.txt": b"the archive's own file\n"})
        self.assertIn("'src'", message)
        self.assertIn("nothing was installed", message)
        self.assertIn("an official package does not carry 'src'", message)
        self.assertIn("Remove 'src' from the package and run setup again", message)

    def test_the_metal_refusal_is_accurate_for_a_macos_package(self):
        message = self.refused({"metal/kernels/qwen.metal": b"kernel void qwen() {}\n"})
        self.assertIn("'metal'", message)
        self.assertIn("Metal kernel sources", message)
        self.assertIn("metal/setup_mac.py", message)
        self.assertNotIn("an official package does not carry 'metal'", message)

    def test_windows_refuses_a_case_variant_of_a_tracked_source_name(self):
        for name in ("SRC", "CMAKELISTS.TXT", "Include"):
            with self.subTest(name=name):
                self.refused({f"{name}/from-the-archive.txt": b"the archive's own file\n"}, WIN=True)

    def test_macos_refuses_a_case_variant_without_the_windows_flag(self):
        for name in ("SRC", "CMAKELISTS.TXT", "Include"):
            with self.subTest(name=name):
                with mock.patch.object(setup, "WIN", False), mock.patch.object(setup.sys, "platform", "darwin"):
                    self.refused({f"{name}/from-the-archive.txt": b"the archive's own file\n"})

    def test_a_previous_engine_holding_source_is_never_deleted(self):
        shutil.rmtree(self.eng / "src")                   # what a displacing archive leaves behind
        put(self.eng / PREV, {"src/main.cpp": b"the tracked source, moved aside earlier\n"})
        linux_archive(self.unpack, "2.0.0")               # an otherwise perfectly good update
        before = snapshot(self.eng)                       # engine/ includes _unpack and .previous
        unpacked = snapshot(self.unpack)
        with self.assertRaises(RuntimeError) as caught:
            self.install()
        self.assertIn("--rollback-engine", str(caught.exception))
        self.assertEqual(snapshot(self.eng), before)
        self.assertEqual(snapshot(self.unpack), unpacked)
        self.assertEqual((self.eng / PREV / "src" / "main.cpp").read_bytes(),
                         b"the tracked source, moved aside earlier\n")
        self.assert_root_unchanged()

    def test_a_previous_engine_holding_a_case_variant_of_source_is_never_deleted(self):
        shutil.rmtree(self.eng / "src")
        put(self.eng / PREV, {"SRC/main.cpp": b"the tracked source, moved aside earlier\n"})
        linux_archive(self.unpack, "2.0.0")
        before = snapshot(self.eng)
        unpacked = snapshot(self.unpack)
        with self.assertRaises(RuntimeError):
            self.install()
        self.assertEqual(snapshot(self.eng), before)
        self.assertEqual(snapshot(self.unpack), unpacked)
        self.assertTrue((self.eng / PREV / "SRC" / "main.cpp").is_file())

    def test_rollback_returns_a_displaced_source_entry_and_keeps_the_archive_copy(self):
        shutil.rmtree(self.eng / "src")
        put(self.eng, {"src/from-the-archive.cpp": b"the archive's own source\n"})
        put(self.eng / PREV, {"src/main.cpp": b"the tracked source, moved aside earlier\n"})
        self.assertEqual(self.rollback(), 0)
        self.assertEqual((self.eng / "src" / "main.cpp").read_bytes(),
                         b"the tracked source, moved aside earlier\n")
        self.assertEqual((self.eng / PREV / "src" / "from-the-archive.cpp").read_bytes(),
                         b"the archive's own source\n")
        self.assert_root_unchanged()


class CallerLevel(EngineTree):
    """The real callers around install_unpacked(): a refusal stops a first install with the reason and no traceback,
    or keeps the engine an update finds; the package that caused it follows that caller's own cleanup contract (a zip
    download setup keeps is deleted, a --prebuilt folder's own file never is, a feed package is named); and a failed
    swap strands neither the engine nor its BUILD.json."""

    def setUp(self):
        super().setUp()
        self.installed = linux_archive(self.eng, "0.0.1")
        self.component = self.root / "component"
        linux_archive(self.component, "9.9.9")
        self.prebuilt = self.root / "prebuilt"
        self.prebuilt.mkdir()
        patcher = mock.patch.object(setup, "_CONTROL_HOME", None)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.object(setup.acquisition, "require", lambda what: None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def captured(self, call):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            got = call()
        return got, out.getvalue()

    def stopped(self, call) -> str:
        """Run a call that must stop setup: exit 1, the reason printed, and no traceback."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit) as caught:
                call()
        self.assertEqual(caught.exception.code, 1)
        self.assertNotIn("Traceback", out.getvalue())
        return out.getvalue()

    @contextlib.contextmanager
    def feed(self):
        run = types.SimpleNamespace(returncode=0, stdout="", stderr="")
        component = types.SimpleNamespace(root=self.component, name="0.2.99-test")
        with mock.patch.object(setup.subprocess, "run", return_value=run), \
             mock.patch.object(setup.engine_component, "resolve", return_value=component):
            yield

    def engine_from_feed(self, updating=False):
        with self.feed():
            return setup.engine_from_feed(self.eng, updating)

    def get_prebuilt(self, updating=False):
        return setup.get_prebuilt(str(self.prebuilt), {"arch": 86, "archs": [86]}, "none", updating=updating)

    def get_prebuilt_hip(self, updating=False):
        return setup.get_prebuilt_hip(str(self.prebuilt), {"arch": "86", "archs": ["86"]}, updating=updating)

    def package(self, name: str, files: dict[str, bytes]) -> Path:
        """A real zip where --prebuilt finds it: the person's own file, not setup's download in engine/."""
        path = self.prebuilt / name
        with zipfile.ZipFile(path, "w") as z:
            for rel, data in files.items():
                z.writestr(rel, data)
        return path

    def test_engine_from_feed_moves_the_old_build_json_into_previous(self):
        got, _ = self.captured(self.engine_from_feed)
        self.assertEqual(got, self.eng)
        self.assertEqual((self.eng / PREV / "BUILD.json").read_bytes(), self.installed["BUILD.json"])
        self.assertFalse((self.eng / "BUILD.json.prev").exists())
        self.assertEqual(json.loads((self.eng / "BUILD.json").read_text(encoding="utf-8"))["version"], "9.9.9")
        self.assertFalse((self.eng / "_unpack").exists())
        self.assertEqual(self.rollback(), 0)              # the caller's swap still rolls back cleanly
        self.assert_files(self.eng, self.installed)

    def test_get_prebuilt_feed_fallback_moves_the_old_build_json_into_previous(self):
        with mock.patch.object(setup, "is_arm64", lambda: True), self.feed():
            got, _ = self.captured(lambda: setup.get_prebuilt("http://example.invalid", {"arch": 86, "archs": [86]},
                                                              "none", updating=True))
        self.assertEqual(got, self.eng)
        self.assertEqual((self.eng / PREV / "BUILD.json").read_bytes(), self.installed["BUILD.json"])
        self.assertFalse((self.eng / "BUILD.json.prev").exists())
        self.assertEqual(json.loads((self.eng / "BUILD.json").read_text(encoding="utf-8"))["version"], "9.9.9")

    def test_an_update_refusal_from_the_feed_keeps_the_engine_and_names_the_package(self):
        put(self.component, {"src/from-the-archive.cpp": b"the archive's own source\n"})
        before = state_without_scratch(self.eng)
        got, out = self.captured(lambda: self.engine_from_feed(updating=True))
        self.assertIsNone(got)
        self.assertIn("'src'", out)
        self.assertIn("nothing was installed", out)
        self.assertIn(str(self.root / "engine-feed"), out)      # the package it left behind, named
        self.assertNotIn("Traceback", out)
        self.assertEqual(state_without_scratch(self.eng), before)
        self.assertFalse((self.eng / "_unpack").exists())
        self.assertFalse((self.eng / "BUILD.json.prev").exists())

    def test_a_first_install_refusal_stops_with_the_reason_and_no_traceback(self):
        put(self.component, {"src/from-the-archive.cpp": b"the archive's own source\n"})
        before = state_without_scratch(self.eng)
        text = self.stopped(self.engine_from_feed)
        self.assertIn("Setup stopped", text)
        self.assertIn("'src'", text)
        self.assertIn("nothing was installed", text)
        self.assertIn(str(self.root / "engine-feed"), text)
        self.assertEqual(state_without_scratch(self.eng), before)
        self.assertFalse((self.eng / "_unpack").exists())

    def test_a_macos_payload_refusal_is_accurate_and_keeps_the_tracked_source(self):
        shutil.rmtree(self.component)
        files = macos_files("9.9.9")
        files["metal/kernels/qwen.metal"] = b"kernel void qwen() {}\n"    # what a Mac package really carries
        put(self.component, files)
        put(self.component, {"engine-component.json": component_manifest("9.9.9", "macos-arm64", "metal", "strata",
                                                                        files)})
        before = state_without_scratch(self.eng)
        text = self.stopped(self.engine_from_feed)
        self.assertIn("'metal'", text)
        self.assertIn("Metal kernel sources", text)
        self.assertIn("metal/setup_mac.py", text)
        self.assertNotIn("an official package does not carry 'metal'", text)
        self.assertEqual(state_without_scratch(self.eng), before)
        self.assertEqual((self.eng / "metal" / "strata.metal").read_bytes(), SOURCE_FILES["metal/strata.metal"])
        self.assertFalse((self.eng / "_unpack").exists())

    def test_a_refused_download_is_deleted_so_the_next_run_fetches_a_fixed_package(self):
        bad = linux_files("9.9.9")
        bad["src/from-the-archive.cpp"] = b"the archive's own source\n"
        user_copy = self.package(setup.PREBUILT_ASSET, bad)
        before = state_without_scratch(self.eng)
        text = self.stopped(self.get_prebuilt)
        self.assertIn("'src'", text)
        self.assertIn("The refused download was deleted", text)
        self.assertTrue(user_copy.is_file())              # the person's own package is not setup's to delete
        self.assertFalse((self.eng / setup.PREBUILT_ASSET).exists())
        self.assertFalse((self.eng / (setup.PREBUILT_ASSET + ".done")).exists())
        self.assertFalse((self.eng / "_unpack").exists())
        self.assertEqual(state_without_scratch(self.eng), before)
        self.package(setup.PREBUILT_ASSET, linux_files("9.9.9"))
        got, _ = self.captured(self.get_prebuilt)          # no stale mark: the fixed package is fetched, not skipped
        self.assertEqual(got, self.eng)
        self.assertEqual(json.loads((self.eng / "BUILD.json").read_text(encoding="utf-8"))["version"], "9.9.9")

    def test_an_update_refusal_of_a_downloaded_zip_keeps_the_installed_engine(self):
        bad = linux_files("9.9.9")
        bad["src/from-the-archive.cpp"] = b"the archive's own source\n"
        self.package(setup.PREBUILT_ASSET, bad)
        before = state_without_scratch(self.eng)
        got, out = self.captured(lambda: self.get_prebuilt(updating=True))
        self.assertIsNone(got)
        self.assertIn("keeping the engine that is installed", out)
        self.assertIn("The refused download was deleted", out)
        self.assertFalse((self.eng / setup.PREBUILT_ASSET).exists())
        self.assertFalse((self.eng / "_unpack").exists())
        self.assertEqual(state_without_scratch(self.eng), before)
        self.assertEqual((self.eng / "BUILD.json").read_bytes(), self.installed["BUILD.json"])

    def test_a_refused_hip_download_is_deleted_and_the_installed_engine_is_kept(self):
        bad = {"strata": b"ELF hip\n", "BUILD.json": build_json("9.9.9", "hip"),
               "src/from-the-archive.cpp": b"the archive's own source\n"}
        user_copy = self.package(setup.WIN_HIP_ASSET, bad)
        before = state_without_scratch(self.eng)
        got, out = self.captured(lambda: self.get_prebuilt_hip(updating=True))
        self.assertIsNone(got)
        self.assertIn("The refused download was deleted", out)
        self.assertTrue(user_copy.is_file())
        self.assertFalse((self.eng / setup.WIN_HIP_ASSET).exists())
        self.assertFalse((self.eng / (setup.WIN_HIP_ASSET + ".done")).exists())
        self.assertFalse((self.eng / "_unpack").exists())
        self.assertEqual(state_without_scratch(self.eng), before)

    def test_a_first_install_hip_refusal_stops_and_deletes_only_setup_s_download(self):
        bad = {"strata": b"ELF hip\n", "BUILD.json": build_json("9.9.9", "hip"),
               "src/from-the-archive.cpp": b"the archive's own source\n"}
        user_copy = self.package(setup.WIN_HIP_ASSET, bad)
        before = state_without_scratch(self.eng)
        text = self.stopped(self.get_prebuilt_hip)
        self.assertIn("Setup stopped", text)
        self.assertIn("'src'", text)
        self.assertIn("The refused download was deleted", text)
        self.assertTrue(user_copy.is_file())
        self.assertFalse((self.eng / setup.WIN_HIP_ASSET).exists())
        self.assertFalse((self.eng / (setup.WIN_HIP_ASSET + ".done")).exists())
        self.assertFalse((self.eng / "_unpack").exists())
        self.assertEqual(state_without_scratch(self.eng), before)

    def test_an_unrelated_runtime_error_is_not_swallowed_or_reported_as_a_refusal(self):
        self.package(setup.PREBUILT_ASSET, linux_files("9.9.9"))
        self.package(setup.WIN_HIP_ASSET, {"strata": b"ELF hip\n", "BUILD.json": build_json("9.9.9", "hip")})
        boom = RuntimeError("a bug elsewhere, not a guard refusal")
        cases = [("engine_from_feed", self.engine_from_feed, None),
                 ("get_prebuilt", self.get_prebuilt, setup.PREBUILT_ASSET),
                 ("get_prebuilt_hip", self.get_prebuilt_hip, setup.WIN_HIP_ASSET)]
        with mock.patch.object(setup, "install_unpacked", side_effect=boom):
            for name, call, asset in cases:
                with self.subTest(caller=name):
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        with self.assertRaises(RuntimeError) as caught:
                            call()
                    self.assertIs(caught.exception, boom)                 # not converted to a refusal
                    self.assertNotIsInstance(caught.exception, setup.EnginePackageRefused)
                    self.assertNotIn("keeping the engine that is installed", out.getvalue())
                    self.assertNotIn("The refused download was deleted", out.getvalue())
                    self.assertNotIn("Setup stopped", out.getvalue())
                    self.assertTrue((self.eng / "_unpack").is_dir())      # the caller's cleanup did not run
                    if asset:
                        self.assertTrue((self.eng / asset).is_file())     # nor was the download dropped
                        self.assertTrue((self.eng / (asset + ".done")).is_file())

    def test_a_failed_swap_in_engine_from_feed_keeps_metadata_and_source(self):
        before = state_without_scratch(self.eng)
        real = setup.shutil.move
        calls = []

        def flaky(src, dst, *a, **k):
            calls.append(str(src))
            if len(calls) == 2:
                raise PermissionError("busy")
            return real(src, dst, *a, **k)

        with contextlib.redirect_stdout(io.StringIO()):
            with mock.patch.object(setup.shutil, "move", flaky):
                with self.assertRaises(OSError):
                    self.engine_from_feed()
        self.assertGreaterEqual(len(calls), 2)
        self.assertEqual(state_without_scratch(self.eng), before)
        self.assertFalse((self.eng / ".previous").exists())
        self.assertFalse((self.eng / "BUILD.json.prev").exists())
        self.assertEqual((self.eng / "BUILD.json").read_bytes(), self.installed["BUILD.json"])
        self.assertTrue((self.eng / "_unpack" / "BUILD.json").is_file())


if __name__ == "__main__":
    unittest.main()
