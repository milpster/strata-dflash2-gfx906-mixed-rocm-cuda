"""P5 (0.2.16): an old clone's UPDATE.bat ends cleanly after the pull that updated it.

A clone of 0.2.15 or earlier runs its own UPDATE.bat. The whole file is one ( ... ) block, so cmd has it in memory, but cmd opens a running
.bat file again after each program it calls. The pull inside it brought the 0.2.16 layout, which had no UPDATE.bat, so after
`call START-HERE.bat --update` cmd printed "The batch file cannot be found." twice and the exit code was 1, though the update had finished
(USERTEST-WIN K6). Upstream fixed that with a short UPDATE.bat at the root: the file is there again, and cmd's saved read position
lies past the end of the short stub, so cmd just ends.

Deliberate fork divergence: upstream 0.2.16 replaced the long root UPDATE.bat with that short stub, while this fork keeps the pre-0.2.16
updater at the root. The root UPDATE.bat is therefore accepted in exactly two shapes: the upstream short stub, or the exact v0.2.15 fork
file (4000 CRLF bytes, 3918 LF bytes, sha256 504ba7c05731377d7525d6320db47c717ec633798dca54f633b195625dd0d310). A third shape is
refused, because an unchecked file means nobody has checked that the K6 reproduction below still describes it.
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
STUB = REPO / "UPDATE.bat"

UPSTREAM_STUB = "upstream-stub"
FORK_V0215 = "fork-v0.2.15"

UPSTREAM_STUB_MAX_BYTES = 3000       # a stub shorter than the read position cmd keeps in v0.2.15's file
FORK_V0215_BYTES = 4000              # v0.2.15's UPDATE.bat with CRLF line ends
FORK_V0215_LF_BYTES = 3918
FORK_V0215_LF_SHA256 = "504ba7c05731377d7525d6320db47c717ec633798dca54f633b195625dd0d310"

OLD_CALL_OFFSET = 3915               # where v0.2.15's file calls START-HERE.bat --update
OLD_RESUME_OFFSET = 3957             # the read position cmd reopens the file at after that call
OLD_PADDING_LINES = 57
OLD_PADDING_LINE_BYTES = 68
OLD_HEAD_BYTES = 39
STUB_CALL = 'call "%~dp0START-HERE.bat" --update %*'
CALL_LINE = "  " + STUB_CALL + "\r\n"
OLD_TAIL = '  if not errorlevel 1 pause\r\n  exit /b\r\n)\r\n'


def padding_line(index: int) -> bytes:
    """One 68-byte line whose length is fixed, so the call below stays on byte 3915 as it was in v0.2.15's file."""
    line = f"  rem padding {index:03d} so that cmd keeps the read position near the end"
    assert len(line) + 2 == OLD_PADDING_LINE_BYTES
    return (line + "\r\n").encode("ascii")


def old_shaped_update_bat() -> bytes:
    """v0.2.15's file: the whole body in one block, the call of START-HERE.bat --update at byte 3915, ends with an exit, 68-byte lines."""
    head = b'@echo off\r\nsetlocal\r\ncd /d "%~dp0"\r\n(\r\n'
    padding = b"".join(padding_line(i) for i in range(OLD_PADDING_LINES))
    return head + padding + CALL_LINE.encode("ascii") + OLD_TAIL.encode("ascii")


def upstream_shaped_stub() -> bytes:
    """The short stub upstream 0.2.16 put at the root: no block, the call, then the error level as the exit code."""
    return ('@echo off\r\nsetlocal\r\ncd /d "%~dp0"\r\n' + CALL_LINE + '  exit /b %errorlevel%\r\n').encode("ascii")


def is_upstream_stub(data: bytes) -> bool:
    text = data.decode("ascii", "replace")
    normalised = text.replace("\r\n", "\n")
    return (len(data) < UPSTREAM_STUB_MAX_BYTES and text.startswith("@echo off")
            and STUB_CALL in text and "exit /b %errorlevel%" in text and "\n\n" not in normalised)


def stub_shape(data: bytes) -> str:
    """Which of the two agreed shapes this root UPDATE.bat is. Anything else is refused."""
    normalised = data.replace(b"\r\n", b"\n")
    if is_upstream_stub(data):
        return UPSTREAM_STUB
    if len(normalised) == FORK_V0215_LF_BYTES and hashlib.sha256(normalised).hexdigest() == FORK_V0215_LF_SHA256:
        return FORK_V0215
    raise AssertionError(
        f"root UPDATE.bat is neither the upstream stub ({UPSTREAM_STUB}, under {UPSTREAM_STUB_MAX_BYTES} bytes returning exit /b "
        f"%errorlevel%) nor the exact {FORK_V0215} file ({FORK_V0215_LF_BYTES} LF bytes, sha256 {FORK_V0215_LF_SHA256}): "
        f"{len(data)} bytes, {len(normalised)} LF bytes, sha256 {hashlib.sha256(normalised).hexdigest()}. "
        "A third shape is refused: state the divergence in this file's header and in the test before accepting it.")


class Fixture(unittest.TestCase):
    def test_the_old_shaped_fixture_is_as_long_as_the_file_it_reproduces(self):
        data = old_shaped_update_bat()
        self.assertEqual(len(data), FORK_V0215_BYTES)
        self.assertEqual(data.count(b"\r\n"), data.count(b"\n"))    # CRLF only, as on the Windows clone that ran it

    def test_the_old_shaped_fixture_puts_the_call_where_v0215_had_it(self):
        data = old_shaped_update_bat()
        self.assertEqual(data.index(CALL_LINE.encode("ascii")), OLD_CALL_OFFSET)
        self.assertEqual(OLD_RESUME_OFFSET, OLD_CALL_OFFSET + len(CALL_LINE))   # the position cmd reopens the file at
        self.assertEqual(OLD_CALL_OFFSET, OLD_HEAD_BYTES + OLD_PADDING_LINES * OLD_PADDING_LINE_BYTES)
        self.assertTrue(data.startswith(b"@echo off\r\n"))

    def test_the_old_shaped_fixture_has_long_lines_and_no_blank_one(self):
        lines = old_shaped_update_bat().split(b"\r\n")
        padding = [line for line in lines if line.startswith(b"  rem padding ")]
        self.assertEqual(len(padding), OLD_PADDING_LINES)
        for line in padding:
            self.assertEqual(len(line) + 2, OLD_PADDING_LINE_BYTES)
        self.assertNotIn(b"\r\n\r\n", old_shaped_update_bat())


class Text(unittest.TestCase):
    def test_the_stub_is_there_and_calls_the_update(self):
        text = STUB.read_bytes().decode("ascii")
        self.assertIn(STUB_CALL, text)
        self.assertTrue(text.startswith("@echo off"))
        self.assertNotIn("\n\n", text.replace("\r\n", "\n"))

    def test_the_stub_is_one_of_the_two_agreed_shapes(self):
        data = STUB.read_bytes()
        shape = stub_shape(data)
        self.assertIn(shape, (UPSTREAM_STUB, FORK_V0215))
        if shape == UPSTREAM_STUB:
            self.assertLess(len(data), UPSTREAM_STUB_MAX_BYTES)          # shorter than the read position of the file it replaces
            self.assertIn("exit /b %errorlevel%", data.decode("ascii"))
        else:
            normalised = data.replace(b"\r\n", b"\n")
            self.assertEqual(len(normalised), FORK_V0215_LF_BYTES)
            self.assertEqual(hashlib.sha256(normalised).hexdigest(), FORK_V0215_LF_SHA256)
            self.assertIn(b"\r\n", data)                                  # cmd reads it on a Windows clone, CRLF as shipped

    def test_the_upstream_stub_shape_is_accepted_and_checked(self):
        data = upstream_shaped_stub()
        self.assertEqual(stub_shape(data), UPSTREAM_STUB)
        self.assertLess(len(data), UPSTREAM_STUB_MAX_BYTES)              # shorter than the read position of the file it replaces
        text = data.decode("ascii")
        self.assertIn(STUB_CALL, text)
        self.assertIn("exit /b %errorlevel%", text)
        self.assertTrue(text.startswith("@echo off"))
        self.assertNotIn("\n\n", text.replace("\r\n", "\n"))

    def test_a_third_shape_is_refused(self):
        data = old_shaped_update_bat()
        short_without_the_exit_code = upstream_shaped_stub().replace(b"exit /b %errorlevel%", b"exit /b 0")
        for broken in (data.replace(b"@echo off", b"@echo on"), data + b"rem\r\n", data[:-1], short_without_the_exit_code):
            with self.assertRaises(AssertionError) as caught:
                stub_shape(broken)
            self.assertIn("third shape is refused", str(caught.exception))

    def test_it_is_a_batch_file_with_cr_lf_line_ends(self):
        self.assertIn(b"\r\n", STUB.read_bytes())
        self.assertIn("*.bat text eol=crlf", (REPO / ".gitattributes").read_text(encoding="utf-8"))


@unittest.skipUnless(sys.platform == "win32" and shutil.which("cmd"), "needs Windows cmd")
class Run(unittest.TestCase):
    def run_update(self, replace_with):
        """Run an old-shaped UPDATE.bat whose START-HERE.bat (fake) does what the pull did: remove it, or put `replace_with` in its place.

        stdin is DEVNULL so that the resumed read of the fixture's own pause line returns at once instead of waiting for a key.
        """
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "UPDATE.bat").write_bytes(old_shaped_update_bat())
            if replace_with is None:
                swap = 'del "%~dp0UPDATE.bat"\r\n'
            else:
                (folder / "UPDATE.new").write_bytes(replace_with)
                swap = 'del "%~dp0UPDATE.bat"\r\ncopy /y "%~dp0UPDATE.new" "%~dp0UPDATE.bat" >nul\r\n'
            (folder / "START-HERE.bat").write_bytes(("@echo off\r\necho fake-start-here %*\r\n" + swap + "exit /b 0\r\n").encode("ascii"))
            env = {k: v for k, v in os.environ.items() if k != "NoDefaultCurrentDirectoryInExePath"}
            done = subprocess.run(["cmd", "/c", str(folder / "UPDATE.bat")], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                  cwd=d, env=env, timeout=60)
        return done

    def test_without_the_stub_the_old_file_ends_with_the_error_and_exit_1(self):
        done = self.run_update(None)                                    # the reproduction of K6
        self.assertEqual(done.returncode, 1)
        self.assertIn("The batch file cannot be found.", done.stderr)

    def test_with_the_stub_it_ends_cleanly(self):
        done = self.run_update(STUB.read_bytes())
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertNotIn("cannot be found", done.stderr)
        self.assertIn("fake-start-here --update", done.stdout)
        self.assertEqual(done.stdout.count("fake-start-here --update"), 1)   # the resumed read past the call runs it once

    def test_the_stub_run_by_hand_passes_its_arguments_and_the_exit_code(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            shutil.copy(STUB, folder / "UPDATE.bat")
            (folder / "START-HERE.bat").write_bytes(b"@echo off\r\necho args=%*\r\nexit /b 3\r\n")
            env = {k: v for k, v in os.environ.items() if k != "NoDefaultCurrentDirectoryInExePath"}
            done = subprocess.run(["cmd", "/c", str(folder / "UPDATE.bat"), "--yes"], stdin=subprocess.DEVNULL, capture_output=True,
                                  text=True, cwd=d, env=env, timeout=60)
        self.assertEqual(done.returncode, 3)
        self.assertIn("args=--update --yes", done.stdout)


if __name__ == "__main__":
    unittest.main()
