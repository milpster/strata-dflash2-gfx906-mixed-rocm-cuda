"""serve/test_progress_reused.py - the "reading the prompt" progress line takes its reused prefix from the engine
(StrataEngine's RESUME count) and, for the split engine, from the engine the request is on now (cur), never from the
Service; an engine a stub or a --batch engine does not own the count for must not make the line claim one.
(no GPU, no pack, no server, no network)

    python -m unittest serve.test_progress_reused -v
"""
from __future__ import annotations

import contextlib
import io
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Service  # noqa: E402
from serve.split import SplitEngine  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def split_engine(prefill, decode, cur) -> SplitEngine:
    """A SplitEngine as _hand_over leaves it, without starting either engine (cur is the engine the request is on)."""
    e = SplitEngine.__new__(SplitEngine)
    e.__dict__.update({"prefill": prefill, "decode": decode, "cur": cur})
    return e


class ReadingThePromptLine(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.template = ChatTemplate(ROOT / "serve/chat_template.jinja")

    def line(self, engine, st: dict) -> str:
        svc = Service(engine, self.tok, self.template)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            svc._progress(0, st=st)
        return out.getvalue().strip()

    def test_a_reused_prefix_is_split_out_of_the_line(self):
        """2026-12-07: positions, not tokens read; the engine's RESUME count says how many were reused."""
        engine = SimpleNamespace(progress=(147245, 147250), reused=141616, batch=0)
        line = self.line(engine, {"prompt_tokens": 147250, "started": time.time() - 5, "first_token": None})
        self.assertIn("reading the prompt: 147,245 of 147,250 tokens, 141,616 reused, 5,634 to read", line)

    def test_without_reuse_the_line_is_as_before(self):
        engine = SimpleNamespace(progress=(5, 800), reused=0)
        line = self.line(engine, {"prompt_tokens": 800, "started": time.time() - 2, "first_token": None})
        self.assertIn("reading the prompt: 5 of 800 tokens, ", line)
        self.assertNotIn("reused", line)

    def test_a_stub_engine_without_progress_or_reused_still_prints(self):
        """The diagnosed AttributeError: self.reused was never the Service's; a stub engine must not stop the line."""
        line = self.line(object(), {"prompt_tokens": 1200, "started": time.time() - 3, "first_token": None})
        self.assertIn("reading the prompt: 1,200 tokens, ", line)
        self.assertNotIn("reused", line)

    def test_a_stub_engine_with_progress_but_no_reused_prints_the_positions(self):
        engine = SimpleNamespace(progress=(40, 1200))
        line = self.line(engine, {"prompt_tokens": 1200, "started": time.time() - 4, "first_token": None})
        self.assertIn("reading the prompt: 40 of 1,200 tokens, ", line)
        self.assertNotIn("reused", line)

    def test_the_split_engine_takes_the_count_from_the_engine_the_request_is_on(self):
        """#4636: SplitEngine.progress is cur's; reused (restored from upstream) must be cur's too, or the line
        takes the prefill engine's positions beside the decode engine's stale count."""
        p = SimpleNamespace(progress=(100, 30000), reused=20000)
        d = SimpleNamespace(progress=None, reused=0)
        reading = split_engine(p, d, p)
        decoding = split_engine(p, d, d)
        self.assertEqual((reading.progress, reading.reused), ((100, 30000), 20000))
        self.assertEqual((decoding.progress, decoding.reused), (None, 0))
        st = {"prompt_tokens": 30000, "started": time.time() - 6, "first_token": None}
        self.assertIn("reading the prompt: 100 of 30,000 tokens, 20,000 reused, 10,000 to read", self.line(reading, st))
        self.assertNotIn("reused", self.line(decoding, st), "the decode engine reused nothing of the read the prefill engine did")

    def test_a_batched_engine_shows_no_split_a_waiting_request_could_claim(self):
        """With --batch the engine's progress/reused belong to whichever request holds the control lines; a request
        waiting for them yields heartbeats with first_token None, so the count is not its own.  The positions stay as
        before (engine-wide, pre-existing); the reused split, which this server adds, is withheld."""
        waiting = {"prompt_tokens": 500, "started": time.time() - 3, "first_token": None}
        reading = {"prompt_tokens": 30000, "started": time.time() - 3, "first_token": None}
        for batch in (1, 2, 4):                        # one slot still makes a waiting request yield heartbeats
            engine = SimpleNamespace(progress=(20480, 30000), reused=16384, batch=batch)
            for st in (waiting, reading):
                line = self.line(engine, st)
                self.assertIn("reading the prompt: 20,480 of 30,000 tokens, ", line)
                self.assertNotIn("reused", line)

    def test_concurrent_batched_requests_never_print_a_split_count(self):
        """Two requests on a batched engine at once (one reading, one waiting): neither line claims the engine's count."""
        engine = SimpleNamespace(progress=(20480, 30000), reused=16384, batch=4)
        lines: list[str] = []
        lock = threading.Lock()
        svc = Service(engine, self.tok, self.template)

        def note(prompt_tokens: int):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                svc._progress(0, st={"prompt_tokens": prompt_tokens, "started": time.time() - 1, "first_token": None})
            with lock:
                lines.append(out.getvalue().strip())

        threads = [threading.Thread(target=note, args=(n,)) for n in (30000, 500)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(5)
        self.assertEqual(len(lines), 2)
        for line in lines:
            self.assertNotIn("reused", line)
            self.assertNotIn("to read", line)


if __name__ == "__main__":
    unittest.main()
