"""Host-only checks for tools/nemochonk_quality_gate.py: no GPU, no engine, no network, no probe run."""
import contextlib
import io
import json
import math
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nemochonk_quality_gate as Q  # noqa: E402

HAVE_NUMPY = True
try:
    import numpy as np
except ImportError:  # pragma: no cover - the compare checks skip without numpy
    HAVE_NUMPY = False


def stub_ids(text):
    """One id per character: a counting rule the chunk cutter can bisect exactly."""
    return [ord(ch) % 97 for ch in text]


def distinct_text(lines=400):
    return "".join(f"line {i:05d} filler words here\n" for i in range(lines))


def quiet():
    """Context manager that swallows stdout and stderr (argparse and SystemExit messages)."""
    return contextlib.redirect_stderr(io.StringIO())


def write_tf(path: Path, rows, k):
    """Write one <id>.tf.bin in the nc_tf_probe layout: int32 P, K; ids, logits, lse.

    `rows` is a list of (logits_full [V], lse, target) triples; the top-K of each row is taken here the
    way topk_row takes it in the probe (descending, lower id first on a tie).
    """
    P = len(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = np.zeros((P, k), dtype=np.int32)
    vals = np.zeros((P, k), dtype=np.float32)
    lse = np.zeros(P, dtype=np.float32)
    for r, (full, row_lse, _) in enumerate(rows):
        order = sorted(range(len(full)), key=lambda i: (-full[i], i))[:k]
        ids[r] = order
        vals[r] = [full[i] for i in order]
        lse[r] = row_lse
    path.write_bytes(struct.pack("<ii", P, k) + ids.tobytes() + vals.astype(np.float32).tobytes()
                     + lse.astype(np.float32).tobytes())


def perturb_lse(src: Path, delta: float) -> bytes:
    """The same tf.bin bytes with every lse moved by delta: other bytes, a KL small enough to keep the bars."""
    raw = bytearray(src.read_bytes())
    P, K = struct.unpack_from("<ii", raw, 0)
    start = 8 + P * K * 8
    for i in range(P):
        value = struct.unpack_from("<f", raw, start + i * 4)[0]
        struct.pack_into("<f", raw, start + i * 4, float(value) + delta)
    return bytes(raw)


def logsumexp(full):
    m = max(full)
    return m + math.log(sum(math.exp(x - m) for x in full))


def synthetic_arm(directory: Path, chunk_ids, targets, *, noise=0.0, seed=0, vocab=8, k=4, nan_row=None):
    """A directory of tf.bin files: one fixed logit field for every arm, plus this arm's optional noise."""
    rng = np.random.default_rng(seed)
    base = np.random.default_rng(0).standard_normal((len(chunk_ids) * 512, vocab)).astype(np.float64)
    directory.mkdir(parents=True, exist_ok=True)
    for index, sid in enumerate(chunk_ids):
        rows = []
        for r, target in enumerate(targets[sid]):
            full = list(base[index * 512 + r])
            if noise:
                full = list(np.asarray(full) + rng.standard_normal(vocab) * noise)
            if nan_row is not None and index == nan_row[0] and r == nan_row[1]:
                full[0] = float("nan")
            rows.append((full, logsumexp(full), target))
        write_tf(directory / f"{sid}.tf.bin", rows, k)
        (directory / f"{sid}.gen.json").write_text(json.dumps({"id": sid, "nan": False}), encoding="utf-8")


class ChunkCut(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_prepare_cuts_exact_chunks_and_pins_them(self):
        corpus = self.root / "corpus.txt"
        corpus.write_text(distinct_text(), encoding="utf-8")
        out = self.root / "ref"
        manifest = Q.prepare(out, stub_ids, corpus=str(corpus), num_chunks=3, chunk_tokens=40,
                             prompt_tokens=16, created="fixed")
        self.assertEqual(manifest["regime"]["scored_total"], 24 * 3)
        self.assertEqual([c["index"] for c in manifest["chunks"]], [0, 1, 2])
        self.assertEqual(len({c["chunk_sha256"] for c in manifest["chunks"]}), 3)
        for chunk in manifest["chunks"]:
            body = (out / "chunks" / f"{chunk['id']}.txt").read_text(encoding="utf-8")
            ids = Q.parse_ids_line((out / chunk["ids_file"]).read_text(encoding="utf-8"))
            self.assertEqual(len(ids), 40)
            self.assertEqual(ids, stub_ids(body))
            self.assertEqual(chunk["ids_sha256"], Q.hashlib.sha256(Q.ids_line(ids)).hexdigest())
            self.assertEqual(chunk["chunk_sha256"], Q.bench().sha256_text(body))
            self.assertEqual(chunk["targets"], ids[16:40])
            self.assertEqual((chunk["off"], chunk["rows"]), (15, 24))
            self.assertEqual((chunk["span"], chunk["chars"], chunk["tokens"]), (39, len(body), 40))

    def test_prepare_is_deterministic_for_the_same_corpus(self):
        corpus = self.root / "corpus.txt"
        corpus.write_text(distinct_text(), encoding="utf-8")
        first = Q.prepare(self.root / "a", stub_ids, corpus=str(corpus), num_chunks=2, chunk_tokens=32,
                          prompt_tokens=8, created="fixed")
        second = Q.prepare(self.root / "b", stub_ids, corpus=str(corpus), num_chunks=2, chunk_tokens=32,
                           prompt_tokens=8, created="fixed")
        self.assertEqual(first["chunks"], second["chunks"])
        for chunk in first["chunks"]:
            self.assertEqual((self.root / "a" / chunk["ids_file"]).read_bytes(),
                             (self.root / "b" / chunk["ids_file"]).read_bytes())

    def test_prepare_refuses_a_corpus_digest_that_does_not_match(self):
        corpus = self.root / "corpus.txt"
        corpus.write_text(distinct_text(), encoding="utf-8")
        with self.assertRaises(SystemExit):
            Q.prepare(self.root / "ref", stub_ids, corpus=str(corpus), corpus_sha256="0" * 64,
                      num_chunks=1, chunk_tokens=32, prompt_tokens=8)

    def test_prepare_refuses_a_corpus_that_holds_too_few_chunks(self):
        corpus = self.root / "corpus.txt"
        corpus.write_text("short line\n", encoding="utf-8")
        with self.assertRaises(SystemExit):
            Q.prepare(self.root / "ref", stub_ids, corpus=str(corpus), num_chunks=4, chunk_tokens=64,
                      prompt_tokens=8)

    def test_prepare_refuses_a_pinned_chunk_whose_token_count_is_stale(self):
        chunk_file = self.root / "pinned.json"
        chunk_file.write_text(json.dumps({"chunks": [{"text": "abcdefghij" * 3, "tokens": 32}]}),
                              encoding="utf-8")
        with self.assertRaises(SystemExit):
            Q.prepare(self.root / "ref", stub_ids, chunk_file=str(chunk_file), num_chunks=1,
                      chunk_tokens=32, prompt_tokens=8)

    def test_load_tokenizer_names_the_two_ways_to_give_one(self):
        with mock.patch.dict(os.environ, {"NEMOCHONK_GGUF": "", "NEMOCHONK_TOKENIZER_DIR": ""}):
            with self.assertRaises(SystemExit) as caught:
                Q.load_tokenizer()
        message = str(caught.exception)
        for needle in ("--gguf", "--tokenizer-dir", "NEMOCHONK_GGUF"):
            self.assertIn(needle, message)
        self.assertEqual(Q.DEFAULT_CORPUS, "/archive/Downloads/wiki.test.raw")

    def test_prepare_accepts_a_pinned_chunk_file(self):
        corpus = self.root / "corpus.txt"
        corpus.write_text(distinct_text(), encoding="utf-8")
        chunks = [distinct_text(20)[i * 32:(i + 1) * 32] for i in range(2)]
        chunk_file = self.root / "pinned.json"
        chunk_file.write_text(json.dumps({"chunks": chunks}), encoding="utf-8")
        manifest = Q.prepare(self.root / "ref", stub_ids, chunk_file=str(chunk_file), num_chunks=2,
                             chunk_tokens=32, prompt_tokens=8, created="fixed")
        self.assertEqual([c["chunk_sha256"] for c in manifest["chunks"]],
                         [Q.bench().sha256_text(text) for text in chunks])
        self.assertIsNone(manifest["chunks"][0]["start"])
        self.assertTrue(manifest["corpus"]["sources"][0].startswith("chunk-file:"))

    def test_prepare_writes_a_manifest_a_run_can_read(self):
        corpus = self.root / "corpus.txt"
        corpus.write_text(distinct_text(), encoding="utf-8")
        Q.prepare(self.root / "ref", stub_ids, corpus=str(corpus), num_chunks=2, chunk_tokens=32,
                  prompt_tokens=8, created="fixed")
        payload = json.loads((self.root / "ref" / "chunks.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["schema"], Q.SCHEMA)
        self.assertEqual(len(payload["chunks"]), 2)
        for chunk in payload["chunks"]:
            self.assertTrue((self.root / "ref" / chunk["ids_file"]).is_file())


class IdsFile(unittest.TestCase):
    def test_ids_line_is_one_line_of_comma_separated_ints(self):
        self.assertEqual(Q.ids_line([1, 2, 3]), b"1,2,3\n")
        self.assertEqual(Q.ids_line([]), b"\n")
        self.assertEqual(Q.parse_ids_line("1,2,3\n"), [1, 2, 3])
        self.assertEqual(Q.parse_ids_line(Q.ids_line([7, 8]).decode("ascii")), [7, 8])

    def test_parse_ids_line_refuses_padding_and_non_integers(self):
        for bad in ("", "\n", " 1,2\n", "1, 2\n", "1,,2\n", "1,x\n", "1;2\n"):
            with self.assertRaises(SystemExit):
                Q.parse_ids_line(bad)

    def test_token_ids_encodes_plain_text_the_way_the_engine_does(self):
        seen = {}

        class FakeTok:
            def encode(self, text, parse_special=False, plain=()):
                seen.update(text=text, parse_special=parse_special, plain=plain)
                return [4, 5, 6]

        self.assertEqual(Q.token_ids(FakeTok(), "abc"), [4, 5, 6])
        self.assertEqual(seen, {"text": "abc", "parse_special": False, "plain": ((0, 3),)})


class PreTokenizerName(unittest.TestCase):
    """D3: a GGUF or directory naming another split rule must be refused, not silently encoded."""

    def test_a_foreign_pre_name_is_refused(self):
        st = Q.bench()._strata_tokenizer()
        for name in ("qwen35", "qwen2", "o200k", "deepseek3", "ling32"):
            with self.subTest(pre=name):
                with self.assertRaises(SystemExit) as caught:
                    Q.check_pre(st, name, "/some/model.gguf")
                self.assertIn("not the 'nemochonk' rule", str(caught.exception))

    def test_an_unknown_pre_name_is_refused_too(self):
        st = Q.bench()._strata_tokenizer()
        with self.assertRaises(SystemExit):
            Q.check_pre(st, "some-future-rule", "/some/model.gguf")

    def test_both_engine_names_pass(self):
        st = Q.bench()._strata_tokenizer()
        for name in ("nemochonk", "tekken-num3"):
            with self.subTest(pre=name):
                self.assertEqual(Q.check_pre(st, name, "/some/model.gguf"), name)

    def test_the_source_is_named_in_the_error(self):
        st = Q.bench()._strata_tokenizer()
        with self.assertRaises(SystemExit) as caught:
            Q.check_pre(st, "o200k", "chunks/pkg/tokenizer.json")
        self.assertIn("chunks/pkg/tokenizer.json", str(caught.exception))

    def test_parse_ids_line_refuses_a_negative_id(self):
        for bad in ("-1,2", "1,-2", "-0"):
            with self.subTest(line=bad):
                with self.assertRaises(SystemExit):
                    Q.parse_ids_line(bad)


class JobArithmetic(unittest.TestCase):
    def test_job_span_never_scores_a_prompt_token(self):
        off, rows = Q.job_span(1024, 512)
        self.assertEqual((off, rows), (511, 512))
        ids = list(range(1024))
        self.assertEqual(Q.scored_targets(ids, 512, rows), ids[512:1024])
        self.assertEqual(off + rows, 1023)

    def test_job_span_refuses_a_chunk_with_no_scored_tail(self):
        for chunk, prompt in ((64, 64), (64, 65), (64, 0)):
            with self.assertRaises(SystemExit):
                Q.job_span(chunk, prompt)

    def test_scored_targets_refuses_too_few_ids(self):
        with self.assertRaises(SystemExit):
            Q.scored_targets(list(range(10)), 8, 4)

    def test_auto_ctx_is_a_power_of_two_that_holds_the_span_with_headroom(self):
        for span in (1, 500, 512, 513, 1023, 1024, 1025, 2048, 4096, 5000):
            ctx = Q.auto_ctx(span)
            self.assertGreaterEqual(ctx, span)
            self.assertEqual(ctx & (ctx - 1), 0)
        self.assertEqual(Q.auto_ctx(1023), 2048)
        self.assertEqual(Q.auto_ctx(2048), 2048)
        self.assertEqual(Q.auto_ctx(2049), 4096)

    def test_probe_command_carries_every_flag_the_probe_reads(self):
        jobs = [{"id": "chunk-00", "off": 511, "rows": 512, "ids_path": "/ref/chunks/chunk-00.ids.txt"},
                {"id": "chunk-01", "off": 511, "rows": 512, "ids_path": "/ref/chunks/chunk-01.ids.txt"}]
        cmd = Q.probe_command("/bin/probe", "/model", "/out/tf", jobs, topk=256, gpu_ids=(0, 1),
                             cpu_threads=7, kv="bf16")
        self.assertEqual(cmd[0], "/bin/probe")
        self.assertEqual(cmd[cmd.index("--model") + 1], "/model")
        self.assertEqual(cmd[cmd.index("--out") + 1], "/out/tf")
        self.assertEqual([cmd[i + 1] for i, a in enumerate(cmd) if a == "--job"],
                         ["chunk-00:511:512:/ref/chunks/chunk-00.ids.txt",
                          "chunk-01:511:512:/ref/chunks/chunk-01.ids.txt"])
        self.assertEqual(cmd[cmd.index("--topk") + 1], "256")
        self.assertEqual(cmd[cmd.index("--ctx") + 1], "2048")
        self.assertEqual(cmd[cmd.index("--gpus") + 1], "2")
        self.assertEqual(cmd[cmd.index("--gpu-ids") + 1], "0,1")
        self.assertEqual(cmd[cmd.index("--cpu-threads") + 1], "7")
        self.assertEqual(cmd[cmd.index("--kv") + 1], "bf16")
        self.assertNotIn("--chunk", cmd)

    def test_probe_command_honours_ctx_and_the_probe_chunk_flag(self):
        jobs = [{"id": "a", "off": 3, "rows": 4, "ids_path": "a.ids.txt"}]
        cmd = Q.probe_command("p", "m", "o", jobs, ctx=4096, probe_chunk=2048)
        self.assertEqual(cmd[cmd.index("--ctx") + 1], "4096")
        self.assertEqual(cmd[cmd.index("--chunk") + 1], "2048")

    def test_probe_command_refuses_an_empty_job_list(self):
        with self.assertRaises(SystemExit):
            Q.probe_command("p", "m", "o", [])


class RunDry(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        ids = self.root / "chunks" / "chunk-00.ids.txt"
        ids.parent.mkdir()
        payload = Q.ids_line([9, 9, 9, 9, 1, 2, 3, 4])
        ids.write_bytes(payload)
        self.ids_path, self.ids_sha = ids, Q.hashlib.sha256(payload).hexdigest()
        self.manifest = {"chunks": [{"id": "chunk-00", "off": 3, "rows": 4, "ids_file": "chunks/chunk-00.ids.txt",
                                     "ids_sha256": self.ids_sha, "chunk_sha256": "b" * 64,
                                     "targets": [1, 2, 3, 4]}]}

    def tearDown(self):
        self.tmp.cleanup()

    def fake_probe(self, payload=b"fake probe\n"):
        path = self.root / "nc_tf_probe"
        path.write_bytes(payload)
        return path

    def test_dry_run_builds_the_plan_and_spawns_nothing(self):
        with mock.patch.object(Q.subprocess, "run", side_effect=AssertionError("subprocess must not run")):
            record = Q.run_probes(self.root / "arm", self.manifest, self.root, probe=self.fake_probe(),
                                  model="/model", dry_run=True)
        self.assertTrue(record["dry_run"])
        self.assertEqual(len(record["jobs"]), 1)
        self.assertEqual(record["jobs"][0]["ids_path"], str((self.root / "chunks" / "chunk-00.ids.txt").resolve()))
        self.assertEqual(record["ctx"], 2048)
        self.assertFalse((self.root / "arm").exists())
        self.assertFalse((self.root / "arm" / "run_manifest.json").exists())

    def test_the_dry_run_writes_no_run_manifest(self):
        with mock.patch.object(Q.subprocess, "run", side_effect=AssertionError("no subprocess")):
            Q.run_probes(self.root / "arm", self.manifest, self.root, probe=self.fake_probe(), model="/model",
                         dry_run=True)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["chunks", "nc_tf_probe"])

    def test_a_stale_ids_pin_is_refused_before_the_probe_runs(self):
        stale = {"chunks": [dict(self.manifest["chunks"][0], ids_sha256="0" * 64)]}
        with mock.patch.object(Q.subprocess, "run", side_effect=AssertionError("the probe must not run")):
            with self.assertRaises(SystemExit) as caught:
                Q.run_probes(self.root / "arm", stale, self.root, probe=self.fake_probe(), model="/model",
                             require_pin=False)
        self.assertIn("no longer match the manifest pin", str(caught.exception))
        self.assertFalse((self.root / "arm").exists())

    def test_a_dry_run_reports_a_stale_pin_without_running(self):
        stale = {"chunks": [dict(self.manifest["chunks"][0], ids_sha256="0" * 64)]}
        with mock.patch.object(Q.subprocess, "run", side_effect=AssertionError("the probe must not run")):
            record = Q.run_probes(self.root / "arm", stale, self.root, probe=self.fake_probe(), model="/model",
                                  dry_run=True)
        self.assertFalse(record["ids_pins_ok"])
        self.assertIn("is not the pinned", record["ids_pins_detail"])

    def test_a_good_pin_is_recorded_as_checked(self):
        with mock.patch.object(Q.subprocess, "run") as runner:
            runner.return_value = mock.Mock(returncode=0, stdout="", stderr="")
            record = Q.run_probes(self.root / "arm", self.manifest, self.root, probe=self.fake_probe(),
                                  model="/model", require_pin=False)
        self.assertTrue(record["ids_pins_ok"])

    def test_a_timed_out_probe_is_recorded_not_raised(self):
        timeout_exc = Q.subprocess.TimeoutExpired(cmd="probe", timeout=5, output=b"partial out", stderr=b"partial err")
        with mock.patch.object(Q.subprocess, "run", side_effect=timeout_exc):
            with contextlib.redirect_stdout(io.StringIO()):
                record = Q.run_probes(self.root / "arm", self.manifest, self.root, probe=self.fake_probe(),
                                      model="/model", require_pin=False, timeout=5)
        self.assertIsNone(record["exit"])
        self.assertTrue(record["timeout"])
        self.assertIn("partial out", record["stdout_tail"])
        self.assertIn("partial err", record["stderr_tail"])
        written = json.loads((self.root / "arm" / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(written["timeout"])
        self.assertIsNone(written["exit"])

    def test_a_non_zero_probe_exit_is_written_and_the_record_kept(self):
        with mock.patch.object(Q.subprocess, "run") as runner:
            runner.return_value = mock.Mock(returncode=7, stdout="rows ok\n", stderr="row 3 failed\n")
            record = Q.run_probes(self.root / "arm", self.manifest, self.root, probe=self.fake_probe(),
                                  model="/model", require_pin=False)
        self.assertEqual(record["exit"], 7)
        written = json.loads((self.root / "arm" / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(written["exit"], 7)
        self.assertIn("row 3 failed", written["stderr_tail"])

    def test_the_printed_command_is_shell_quoted(self):
        jobs = [{"id": "a", "off": 1, "rows": 2, "ids_path": "/path with space/a.ids.txt"}]
        quoted = Q.shlex.join(Q.probe_command("p", "m", "o", jobs))
        self.assertIn("/path with space/a.ids.txt", quoted)
        self.assertIn("'a:1:2:/path with space/a.ids.txt'", quoted)

    def test_a_probe_whose_digest_is_not_the_pin_is_refused(self):
        with self.assertRaises(SystemExit):
            Q.run_probes(self.root / "arm", self.manifest, self.root, probe=self.fake_probe(), model="/model")

    def test_an_other_probe_needs_the_explicit_flag(self):
        with mock.patch.object(Q.subprocess, "run") as runner:
            runner.return_value = mock.Mock(returncode=0, stdout="ok\n", stderr="")
            record = Q.run_probes(self.root / "arm", self.manifest, self.root, probe=self.fake_probe(),
                                  model="/model", require_pin=False)
        self.assertFalse(record["probe_pinned"])
        self.assertEqual(record["exit"], 0)
        self.assertEqual(runner.call_args[0][0], record["argv"])
        written = json.loads((self.root / "arm" / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(written["argv"], record["argv"])
        self.assertEqual(written["probe"]["sha256"], Q.probe_digest(self.root / "nc_tf_probe")["sha256"])

    def test_targets_come_from_the_ids_file_when_the_manifest_carries_none(self):
        manifest = {"chunks": [{"id": "chunk-00", "off": 2, "rows": 3, "ids_file": "chunks/chunk-00.ids.txt"}]}
        ids = self.root / "chunks" / "chunk-00.ids.txt"
        ids.parent.mkdir(exist_ok=True)
        ids.write_bytes(Q.ids_line([9, 9, 9, 4, 5, 6]))
        record = Q.run_probes(self.root / "arm", manifest, self.root, probe=self.fake_probe(), model="/model",
                              dry_run=True)
        # off = 2 means 3 prompt ids, so the rows predict ids[3..5]
        self.assertEqual(record["jobs"][0]["targets"], [4, 5, 6])

    def test_a_missing_probe_binary_is_recorded_not_raised(self):
        info = Q.probe_digest(self.root / "nope")
        self.assertFalse(info["exists"])
        self.assertIsNone(info["sha256"])

    def test_the_pinned_probe_digest_is_a_full_sha256(self):
        self.assertEqual(len(Q.PROBE_SHA256), 64)
        int(Q.PROBE_SHA256, 16)


@unittest.skipUnless(HAVE_NUMPY, "the compare path reuses q4_exact.py, which needs numpy")
class CompareMath(unittest.TestCase):
    chunk = "chunk-00"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ref = self.root / "ref"
        self.run = self.root / "run"
        self.targets = {self.chunk: [0, 1, 2, 3, 0, 1, 2, 3]}

    def tearDown(self):
        self.tmp.cleanup()

    def jobs(self):
        return {self.chunk: {"id": self.chunk, "off": 7, "rows": 8, "targets": self.targets[self.chunk]}}

    def compare(self, **kwargs):
        kwargs.setdefault("jobs", self.jobs())
        kwargs.setdefault("k", 4)          # the fixtures carry top-4 rows
        with quiet():
            return Q.compare_arms(self.ref, self.run, **kwargs)

    def gate(self, results, name):
        return next(g for g in results["gates"] if g["gate"] == name)

    def test_one_hot_rows_give_an_exact_ppl(self):
        rows = [([2.0, 1.0, 0.0, 0.0], logsumexp([2.0, 1.0, 0.0, 0.0]), 0)] * 4
        write_tf(self.ref / f"{self.chunk}.tf.bin", rows, 4)
        write_tf(self.run / f"{self.chunk}.tf.bin", rows, 4)
        jobs = {self.chunk: {"id": self.chunk, "off": 3, "rows": 4, "targets": [0, 0, 0, 0]}}
        out = self.compare(jobs=jobs)
        expected = math.exp(logsumexp([2.0, 1.0, 0.0, 0.0]) - 2.0)
        self.assertAlmostEqual(out["ref_metrics"]["ppl"], expected, places=5)
        self.assertEqual(out["ref_metrics"]["clamped"], 0)
        self.assertAlmostEqual(out["delta_ppl_pct"], 0.0, places=6)

    def test_a_target_outside_the_top_k_is_clamped_and_counted(self):
        rows = [([2.0, 1.0, 0.0, 0.0], logsumexp([2.0, 1.0, 0.0, 0.0]), 3)] * 4
        write_tf(self.ref / f"{self.chunk}.tf.bin", rows, 2)
        write_tf(self.run / f"{self.chunk}.tf.bin", rows, 2)
        jobs = {self.chunk: {"id": self.chunk, "off": 3, "rows": 4, "targets": [3, 3, 3, 3]}}
        out = self.compare(jobs=jobs, k=2)
        self.assertEqual(out["ref_metrics"]["clamped"], 4)
        expected = math.exp(logsumexp([2.0, 1.0, 0.0, 0.0]) - 1.0)
        self.assertAlmostEqual(out["ref_metrics"]["ppl"], expected, places=5)

    def test_identical_arms_have_zero_kl_and_are_byte_identical(self):
        synthetic_arm(self.ref, [self.chunk], self.targets)
        self.run.mkdir()
        (self.run / f"{self.chunk}.tf.bin").write_bytes((self.ref / f"{self.chunk}.tf.bin").read_bytes())
        out = self.compare(same_config=True)
        self.assertAlmostEqual(out["kl_all_mean"], 0.0, places=9)
        self.assertAlmostEqual(out["delta_ppl_pct"], 0.0, places=6)
        self.assertEqual(out["top1_pct"], 100.0)
        self.assertEqual(self.gate(out, "G1-IDENTITY")["kind"], "gate")
        self.assertTrue(self.gate(out, "G1-IDENTITY")["ok"])
        self.assertTrue(out["passed"])

    def test_identity_is_informational_without_same_config(self):
        synthetic_arm(self.ref, [self.chunk], self.targets)
        synthetic_arm(self.run, [self.chunk], self.targets)
        src = self.ref / f"{self.chunk}.tf.bin"
        (self.run / f"{self.chunk}.tf.bin").write_bytes(perturb_lse(src, 1e-6))
        out = self.compare()
        self.assertEqual(self.gate(out, "G1-IDENTITY")["kind"], "info")
        self.assertFalse(self.gate(out, "G1-IDENTITY")["ok"])
        self.assertTrue(out["passed"])

    def test_a_nan_row_fails_the_nan_gate(self):
        synthetic_arm(self.ref, [self.chunk], self.targets)
        synthetic_arm(self.run, [self.chunk], self.targets, noise=1e-4, seed=3, nan_row=(0, 2))
        out = self.compare()
        self.assertGreater(out["nonfinite"], 0)
        self.assertFalse(self.gate(out, "G2-NAN")["ok"])
        self.assertFalse(out["passed"])

    def test_a_gen_json_nan_flag_fails_the_nan_gate(self):
        synthetic_arm(self.ref, [self.chunk], self.targets)
        synthetic_arm(self.run, [self.chunk], self.targets, noise=1e-4, seed=3)
        (self.run / f"{self.chunk}.gen.json").write_text(json.dumps({"id": self.chunk, "nan": True}),
                                                         encoding="utf-8")
        out = self.compare()
        self.assertFalse(self.gate(out, "G2-NAN")["ok"])

    def test_an_unparseable_gen_json_fails_the_nan_gate_instead_of_failing_open(self):
        for payload in ("{not json", "[1, 2, 3]", "null", '"a string"'):
            with self.subTest(payload=payload):
                synthetic_arm(self.ref, [self.chunk], self.targets)
                synthetic_arm(self.run, [self.chunk], self.targets, noise=1e-4, seed=3)
                (self.run / f"{self.chunk}.gen.json").write_text(payload, encoding="utf-8")
                out = self.compare()
                self.assertFalse(self.gate(out, "G2-NAN")["ok"])
                self.assertFalse(out["passed"])

    def test_a_missing_gen_json_is_allowed_for_a_hand_built_arm(self):
        synthetic_arm(self.ref, [self.chunk], self.targets)
        synthetic_arm(self.run, [self.chunk], self.targets)
        (self.ref / f"{self.chunk}.gen.json").unlink()
        (self.run / f"{self.chunk}.gen.json").unlink()
        out = self.compare()
        self.assertTrue(self.gate(out, "G2-NAN")["ok"])

    def test_only_the_good_arm_s_gen_json_keeps_the_nan_gate_green(self):
        synthetic_arm(self.ref, [self.chunk], self.targets)
        synthetic_arm(self.run, [self.chunk], self.targets)
        (self.ref / f"{self.chunk}.gen.json").write_text(json.dumps({"id": self.chunk, "nan": True}),
                                                        encoding="utf-8")
        out = self.compare()
        self.assertFalse(self.gate(out, "G2-NAN")["ok"])

    def test_a_signed_delta_ppl_bar_never_fails_a_better_arm(self):
        # the RUN arm's target logits sit far above REF's, so its PPL is better by more than the whole bar
        rows = [([2.0, 1.0, 0.0, 0.0], logsumexp([2.0, 1.0, 0.0, 0.0]), 0) for _ in range(8)]
        write_tf(self.ref / f"{self.chunk}.tf.bin", rows, 4)
        better = [([6.0, 1.0, 0.0, 0.0], logsumexp([6.0, 1.0, 0.0, 0.0]), 0) for _ in range(8)]
        write_tf(self.run / f"{self.chunk}.tf.bin", better, 4)
        jobs = {self.chunk: {"id": self.chunk, "off": 7, "rows": 8, "targets": [0] * 8}}
        out = self.compare(jobs=jobs)
        self.assertLess(out["delta_ppl_pct"], 0.0)
        self.assertGreater(abs(out["delta_ppl_pct"]), 0.5)
        self.assertTrue(self.gate(out, "G4-PPL")["ok"])
        self.assertIn("bar <= +0.5", self.gate(out, "G4-PPL")["detail"])

    def test_a_worse_arm_fails_the_signed_ppl_bar(self):
        rows = [([2.0, 1.0, 0.0, 0.0], logsumexp([2.0, 1.0, 0.0, 0.0]), 0) for _ in range(8)]
        write_tf(self.ref / f"{self.chunk}.tf.bin", rows, 4)
        worse = [([1.0, 0.0, 0.0, 0.0], logsumexp([1.0, 0.0, 0.0, 0.0]), 0) for _ in range(8)]
        write_tf(self.run / f"{self.chunk}.tf.bin", worse, 4)
        jobs = {self.chunk: {"id": self.chunk, "off": 7, "rows": 8, "targets": [0] * 8}}
        out = self.compare(jobs=jobs)
        self.assertGreater(out["delta_ppl_pct"], 0.5)
        self.assertFalse(self.gate(out, "G4-PPL")["ok"])

    def test_comparing_an_arm_with_itself_is_refused(self):
        synthetic_arm(self.ref, [self.chunk], self.targets)
        with self.assertRaises(SystemExit) as caught:
            with quiet():
                Q.compare_arms(self.ref, self.ref, jobs=self.jobs(), k=4)
        self.assertIn("same directory", str(caught.exception))

    def test_the_same_directory_through_a_symlink_is_still_refused(self):
        synthetic_arm(self.ref, [self.chunk], self.targets)
        link = self.root / "link"
        try:
            link.symlink_to(self.ref, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are not available here")
        with self.assertRaises(SystemExit):
            with quiet():
                Q.compare_arms(self.ref, link, jobs=self.jobs(), k=4)

    def test_arms_with_different_top_k_widths_are_refused(self):
        synthetic_arm(self.ref, [self.chunk], self.targets, k=4)
        synthetic_arm(self.run, [self.chunk], self.targets, k=3)
        with self.assertRaises(SystemExit) as caught:
            self.compare(k=3)
        self.assertIn("different top-K widths", str(caught.exception))

    def test_a_width_mismatch_can_be_accepted_on_purpose(self):
        synthetic_arm(self.ref, [self.chunk], self.targets, k=4)
        synthetic_arm(self.run, [self.chunk], self.targets, k=3)
        out = self.compare(k=3, allow_width_mismatch=True)
        self.assertEqual(out["rows"], 8)

    def test_a_k_wider_than_the_support_is_refused(self):
        synthetic_arm(self.ref, [self.chunk], self.targets, k=4)
        synthetic_arm(self.run, [self.chunk], self.targets, k=4)
        with self.assertRaises(SystemExit) as caught:
            self.compare(k=99)
        self.assertIn("wider than the arms' top-K", str(caught.exception))

    def test_an_overflowing_ppl_is_infinite_rather_than_a_traceback(self):
        # the target carries logprob -800, so exp(-mean) overflows and the PPL must be inf, not a raise
        rows = [([-900.0, -901.0, -902.0, -903.0], -100.0, 0) for _ in range(8)]
        write_tf(self.ref / f"{self.chunk}.tf.bin", rows, 4)
        write_tf(self.run / f"{self.chunk}.tf.bin", rows, 4)
        jobs = {self.chunk: {"id": self.chunk, "off": 7, "rows": 8, "targets": [0] * 8}}
        out = self.compare(jobs=jobs)
        self.assertEqual(out["ref_metrics"]["ppl"], float("inf"))
        self.assertFalse(self.gate(out, "G0-SHAPE")["ok"])
        self.assertFalse(out["passed"])

    def test_noisy_logits_fail_the_kl_and_top1_bars(self):
        synthetic_arm(self.ref, [self.chunk], self.targets)
        synthetic_arm(self.run, [self.chunk], self.targets, noise=3.0, seed=5)
        out = self.compare()
        self.assertGreater(out["kl_all_mean"], Q.BARS["kl_mean"])
        self.assertFalse(self.gate(out, "G4-KL-MEAN")["ok"])
        self.assertLess(out["top1_pct"], Q.BARS["top1_pct"])
        self.assertFalse(self.gate(out, "G4-TOP1")["ok"])

    def test_the_p99_rides_below_the_maximum(self):
        synthetic_arm(self.ref, [self.chunk], self.targets)
        synthetic_arm(self.run, [self.chunk], self.targets, noise=1e-6, seed=7)
        out = self.compare()
        self.assertLessEqual(out["kl_all_p99"], out["kl_max"])
        self.assertAlmostEqual(out["top1_pct"], 100.0)
        self.assertTrue(self.gate(out, "G4-KL-P99")["ok"])

    def test_the_summary_line_states_the_ppl_bar_as_one_sided_like_the_gate(self):
        synthetic_arm(self.ref, [self.chunk], self.targets)
        synthetic_arm(self.run, [self.chunk], self.targets, noise=1e-3, seed=11)
        out = self.compare()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            Q.print_report(out)
        text = buf.getvalue()
        self.assertIn("(bar <= +0.5 %, one sided", text)
        self.assertIn("bar <= +0.5 % (operator engine-parity bar, one sided", self.gate(out, "G4-PPL")["detail"])
        self.assertNotIn("(bar <= 0.5 %)", text)

    def test_arm_nan_flag_reports_absence_apart_from_a_defect(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(Q.arm_nan_flag(root, "missing"))
            (root / "bad.gen.json").write_text("{not json", encoding="utf-8")
            self.assertIs(Q.arm_nan_flag(root, "bad"), True)
            (root / "clean.gen.json").write_text(json.dumps({"id": "clean", "nan": False}), encoding="utf-8")
            self.assertIs(Q.arm_nan_flag(root, "clean"), False)

    def test_the_report_prints_absolute_ppl_and_the_comparison_numbers(self):
        synthetic_arm(self.ref, [self.chunk], self.targets)
        synthetic_arm(self.run, [self.chunk], self.targets, noise=1e-3, seed=11)
        out = self.compare()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            Q.print_report(out)
        text = buf.getvalue()
        for needle in ("PPL (absolute", "delta PPL", "RUN against REF: top-1", "GATE G2-NAN",
                       "bars: the operator's engine-parity bars", "LABEL NOT COMPARABLE", "overall:"):
            self.assertIn(needle, text)
        self.assertIn(f"{out['ref_metrics']['ppl']:>16.6f}", text)
        self.assertIn(f"{out['run_metrics']['ppl']:>16.6f}", text)

    def test_targets_come_from_the_ids_file_when_the_manifest_carries_none(self):
        synthetic_arm(self.ref, [self.chunk], self.targets)
        synthetic_arm(self.run, [self.chunk], self.targets, noise=1e-4, seed=3)
        manifest = self.root / "chunks.json"
        manifest.write_text(json.dumps({"chunks": [{"id": self.chunk, "off": 7, "rows": 8,
                                                   "ids_file": "chunks/chunk-00.ids.txt"}]}), encoding="utf-8")
        (self.root / "chunks").mkdir()
        ids = [55] * 8 + self.targets[self.chunk] + [66] * 8
        (self.root / "chunks" / "chunk-00.ids.txt").write_bytes(Q.ids_line(ids))
        jobs, source = Q.resolve_jobs(str(manifest))
        self.assertEqual(Q.job_targets(jobs[self.chunk], self.root), self.targets[self.chunk])
        with quiet():
            from_file = Q.compare_arms(self.ref, self.run, manifest_dir=self.root, jobs=jobs, k=4)
        inline = self.compare()
        self.assertEqual(from_file["rows"], 8)
        self.assertAlmostEqual(from_file["ref_metrics"]["ppl"], inline["ref_metrics"]["ppl"], places=6)
        self.assertAlmostEqual(from_file["kl_all_mean"], inline["kl_all_mean"], places=9)

    def test_clustering_the_kl_matches_q4_exact_compare_pair(self):
        synthetic_arm(self.ref, [self.chunk], self.targets)
        synthetic_arm(self.run, [self.chunk], self.targets, noise=0.5, seed=13)
        out = self.compare()
        module = Q.q4()
        pair = module.compare_pair(Q.arm_seq(self.ref, self.chunk), Q.arm_seq(self.run, self.chunk), 4, 0.0)
        self.assertEqual(pair["positions"], out["rows"])
        self.assertAlmostEqual(pair["kl_sum"], out["kl_all_mean"] * out["rows"], places=6)
        self.assertEqual(pair["top1"], round(out["top1_pct"] * out["rows"] / 100.0))

    def test_a_quant_reference_arm_is_reported_and_never_gated(self):
        synthetic_arm(self.ref, [self.chunk], self.targets)
        synthetic_arm(self.run, [self.chunk], self.targets, noise=1e-4, seed=3)
        other = self.root / "q8"
        synthetic_arm(other, [self.chunk], self.targets, noise=0.2, seed=17)
        plain = self.compare()
        with_extra = self.compare(quant_reference=[f"q8={other}"])
        self.assertEqual([g["gate"] for g in plain["gates"]], [g["gate"] for g in with_extra["gates"]])
        self.assertEqual(with_extra["passed"], plain["passed"])
        self.assertEqual(with_extra["quant_reference"][0]["label"], "q8")
        self.assertEqual(with_extra["quant_reference"][0]["rows"], 8)
        self.assertIn("operator", with_extra["quant_reference"][0]["note"])

    def test_a_quant_reference_without_label_or_directory_is_refused(self):
        synthetic_arm(self.ref, [self.chunk], self.targets)
        synthetic_arm(self.run, [self.chunk], self.targets)
        with self.assertRaises(SystemExit):
            self.compare(quant_reference=["nodir="])

    def test_an_ids_file_that_no_longer_matches_its_pin_fails_coverage(self):
        synthetic_arm(self.ref, [self.chunk], self.targets)
        synthetic_arm(self.run, [self.chunk], self.targets)
        ids = self.root / "chunks" / "chunk-00.ids.txt"
        ids.parent.mkdir()
        ids.write_bytes(Q.ids_line([7] * 8 + self.targets[self.chunk]))
        jobs = {self.chunk: {"id": self.chunk, "off": 7, "rows": 8, "ids_path": str(ids),
                             "ids_sha256": "0" * 64, "targets": self.targets[self.chunk]}}
        out = self.compare(jobs=jobs)
        self.assertFalse(self.gate(out, "G0-COVERAGE")["ok"])
        self.assertIn("no longer match their pin", self.gate(out, "G0-COVERAGE")["detail"])
        self.assertFalse(out["passed"])

    def test_an_ids_file_that_still_matches_its_pin_passes_coverage(self):
        synthetic_arm(self.ref, [self.chunk], self.targets)
        synthetic_arm(self.run, [self.chunk], self.targets)
        ids = self.root / "chunks" / "chunk-00.ids.txt"
        ids.parent.mkdir()
        payload = Q.ids_line([7] * 8 + self.targets[self.chunk])
        ids.write_bytes(payload)
        jobs = {self.chunk: {"id": self.chunk, "off": 7, "rows": 8, "ids_path": str(ids),
                             "ids_sha256": Q.hashlib.sha256(payload).hexdigest(),
                             "targets": self.targets[self.chunk]}}
        out = self.compare(jobs=jobs)
        self.assertTrue(self.gate(out, "G0-COVERAGE")["ok"])
        self.assertIn("still matches its sha256", self.gate(out, "G0-COVERAGE")["detail"])

    def test_a_chunk_on_one_side_only_is_refused(self):
        synthetic_arm(self.ref, [self.chunk], self.targets)
        synthetic_arm(self.run, [self.chunk], self.targets)
        (self.run / "chunk-99.tf.bin").write_bytes((self.run / f"{self.chunk}.tf.bin").read_bytes())
        with self.assertRaises(SystemExit):
            self.compare()

    def test_a_chunk_with_no_job_span_is_refused(self):
        synthetic_arm(self.ref, [self.chunk], self.targets)
        synthetic_arm(self.run, [self.chunk], self.targets)
        with self.assertRaises(SystemExit):
            self.compare(jobs={})

    def test_a_row_count_that_disagrees_with_the_job_is_refused(self):
        rows = [([2.0, 1.0, 0.0, 0.0], logsumexp([2.0, 1.0, 0.0, 0.0]), 0)] * 4
        write_tf(self.ref / f"{self.chunk}.tf.bin", rows, 4)
        write_tf(self.run / f"{self.chunk}.tf.bin", rows, 4)
        with self.assertRaises(SystemExit):
            self.compare()

    def test_q4_exact_is_imported_by_path_not_forked(self):
        module = Q.q4()
        self.assertEqual(Path(module.__file__).resolve(), Q.Q4_EXACT_PATH)
        self.assertTrue(callable(module.read_tf_bin))
        self.assertTrue(callable(module._kl_support))


class OfflineAndDeviceFree(unittest.TestCase):
    """The prepare and compare paths must not open a socket, spawn a process or touch the engine."""

    def test_prepare_and_compare_spawn_nothing_and_open_no_socket(self):
        import socket

        def refuse(*_a, **_k):
            raise AssertionError("the host-only modes must not spawn or connect")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "corpus.txt").write_text(distinct_text(), encoding="utf-8")
            with mock.patch.object(Q.subprocess, "run", refuse), mock.patch.object(socket, "socket", refuse):
                Q.prepare(root / "ref", stub_ids, corpus=str(root / "corpus.txt"), num_chunks=2,
                          chunk_tokens=32, prompt_tokens=8, created="fixed")
                if HAVE_NUMPY:
                    targets = {"chunk-00": list(range(8)), "chunk-01": list(range(8))}
                    synthetic_arm(root / "refarm", ["chunk-00", "chunk-01"], targets)
                    synthetic_arm(root / "runarm", ["chunk-00", "chunk-01"], targets, noise=1e-4, seed=3)
                    jobs = {sid: {"id": sid, "off": 7, "rows": 8, "targets": targets[sid]}
                            for sid in targets}
                    with contextlib.redirect_stdout(io.StringIO()):
                        out = Q.compare_arms(root / "refarm", root / "runarm", jobs=jobs, k=4)
                    self.assertEqual(out["rows"], 16)

    def test_the_tool_file_holds_no_network_or_gpu_call(self):
        source = Path(Q.__file__).read_text(encoding="utf-8")
        for forbidden in ("urllib", "http.client", "requests.", "socket.", "torch", "cuda", "rocm", "nvidia-smi"):
            self.assertNotIn(forbidden, source)

    def test_the_git_head_is_read_without_running_git(self):
        with mock.patch.object(Q.subprocess, "run", side_effect=AssertionError("no subprocess")):
            head = Q.git_head()
        self.assertTrue(head["head"] is None or len(head["head"]) == 40)


class MainExitCodes(unittest.TestCase):
    """The exit code contract of main(): 0 every gate passed, 1 a gate failed, 2 a bad invocation."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.targets = {"chunk-00": [0, 1, 2, 3] * 2}
        self.jobs = {sid: {"id": sid, "off": 7, "rows": 8, "targets": t} for sid, t in self.targets.items()}

    def tearDown(self):
        self.tmp.cleanup()

    def arms(self, noise):
        ref, run = self.root / "ref", self.root / "run"
        synthetic_arm(ref, ["chunk-00"], self.targets)
        synthetic_arm(run, ["chunk-00"], self.targets, noise=noise, seed=5)
        return ref, run

    def manifest(self):
        """A chunks.json shaped like --prepare's, with a real ids file whose digest matches."""
        path = self.root / "chunks.json"
        chunks = []
        for sid, targets in self.targets.items():
            ids = self.root / "chunks" / f"{sid}.ids.txt"
            ids.parent.mkdir(exist_ok=True)
            payload = Q.ids_line([0] * 8 + targets)
            ids.write_bytes(payload)
            chunks.append({"id": sid, "off": 7, "rows": 8, "ids_file": f"chunks/{sid}.ids.txt",
                           "ids_sha256": Q.hashlib.sha256(payload).hexdigest(), "targets": targets})
        path.write_text(json.dumps({"chunks": chunks}), encoding="utf-8")
        return path

    def test_a_passing_compare_exits_zero(self):
        ref, run = self.arms(1e-6)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = Q.main(["--compare", "--manifest", str(self.manifest()), "--ref-dir", str(ref),
                           "--run-dir", str(run), "--k", "4"])
        self.assertEqual(code, 0)
        self.assertIn("overall: PASS", buf.getvalue())
        self.assertTrue((run / "compare.json").is_file())

    def test_a_failing_compare_exits_one(self):
        ref, run = self.arms(3.0)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = Q.main(["--compare", "--manifest", str(self.manifest()), "--ref-dir", str(ref),
                           "--run-dir", str(run), "--k", "4"])
        self.assertEqual(code, 1)
        self.assertIn("overall: FAIL", buf.getvalue())

    def test_a_bad_invocation_exits_two(self):
        for argv in (["--compare"], ["--compare", "--ref-dir", "/nonexistent", "--run-dir", "/nonexistent"],
                     ["--run"], ["--prepare"]):
            with self.subTest(argv=argv):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as caught:
                        Q.parse_args(argv)
                self.assertEqual(caught.exception.code, 2)

    def test_a_non_zero_probe_exit_makes_main_return_one(self):
        self.arms(0.0)
        probe = self.root / "nc_tf_probe"
        probe.write_bytes(b"fake\n")
        with mock.patch.object(Q.subprocess, "run") as runner:
            runner.return_value = mock.Mock(returncode=8, stdout="", stderr="row 1 failed")
            with contextlib.redirect_stdout(io.StringIO()):
                code = Q.main(["--run", "--manifest", str(self.manifest()), "--probe-bin", str(probe),
                               "--model", "/m", "--out", str(self.root / "arm"), "--allow-other-probe"])
        self.assertEqual(code, 1)
        written = json.loads((self.root / "arm" / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(written["exit"], 8)

    def test_a_timed_out_probe_makes_main_return_one(self):
        self.arms(0.0)
        probe = self.root / "nc_tf_probe"
        probe.write_bytes(b"fake\n")
        with mock.patch.object(Q.subprocess, "run",
                               side_effect=Q.subprocess.TimeoutExpired(cmd="p", timeout=1)):
            with contextlib.redirect_stdout(io.StringIO()):
                code = Q.main(["--run", "--manifest", str(self.manifest()), "--probe-bin", str(probe),
                               "--model", "/m", "--out", str(self.root / "arm"), "--allow-other-probe"])
        self.assertEqual(code, 1)
        written = json.loads((self.root / "arm" / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(written["timeout"])

    def test_a_successful_probe_exit_makes_main_return_zero(self):
        self.arms(0.0)
        probe = self.root / "nc_tf_probe"
        probe.write_bytes(b"fake\n")
        with mock.patch.object(Q.subprocess, "run") as runner:
            runner.return_value = mock.Mock(returncode=0, stdout="ok", stderr="")
            with contextlib.redirect_stdout(io.StringIO()):
                code = Q.main(["--run", "--manifest", str(self.manifest()), "--probe-bin", str(probe),
                               "--model", "/m", "--out", str(self.root / "arm"), "--allow-other-probe"])
        self.assertEqual(code, 0)

    def test_a_dry_run_needs_no_probe_and_exits_zero(self):
        self.arms(0.0)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = Q.main(["--run", "--manifest", str(self.manifest()), "--probe-bin", str(self.root / "missing"),
                           "--out", str(self.root / "arm"), "--dry-run"])
        self.assertEqual(code, 0)
        self.assertIn("dry run", buf.getvalue())
        self.assertFalse((self.root / "arm").exists())

    def test_a_stale_ids_pin_makes_the_run_mode_refuse(self):
        self.arms(0.0)
        manifest = self.root / "stale.json"
        ids = self.root / "chunks" / "chunk-00.ids.txt"
        ids.parent.mkdir()
        ids.write_bytes(Q.ids_line([0] * 16))
        manifest.write_text(json.dumps({"chunks": [{"id": "chunk-00", "off": 7, "rows": 8,
                                                   "ids_file": "chunks/chunk-00.ids.txt",
                                                   "ids_sha256": "0" * 64}]}), encoding="utf-8")
        probe = self.root / "nc_tf_probe"
        probe.write_bytes(b"fake\n")
        with mock.patch.object(Q.subprocess, "run", side_effect=AssertionError("the probe must not run")):
            with self.assertRaises(SystemExit) as caught:
                Q.main(["--run", "--manifest", str(manifest), "--probe-bin", str(probe), "--model", "/m",
                        "--out", str(self.root / "arm"), "--allow-other-probe"])
        self.assertIn("no longer match the manifest pin", str(caught.exception))


class CreatedPassthrough(unittest.TestCase):
    """nit 4: --created reaches chunks.json through main --prepare, so a manifest is reproducible byte for byte."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.corpus = self.root / "corpus.txt"
        self.corpus.write_text(distinct_text(120), encoding="utf-8")
        # load_tokenizer is patched, so the GGUF only has to satisfy the argument check
        self.gguf = self.root / "fake.gguf"
        self.gguf.write_bytes(b"GGUF")
        self.cmd = ["--prepare", "--gguf", str(self.gguf), "--corpus", str(self.corpus), "--num-chunks", "2",
                    "--chunk-tokens", "32", "--prompt-tokens", "8"]

    def tearDown(self):
        self.tmp.cleanup()

    def prepare(self, out, created):
        argv = self.cmd + ["--out", str(out)] + (["--created", created] if created else [])
        with mock.patch.object(Q, "load_tokenizer", return_value=(None, {"source": "stub", "pre": "nemochonk",
                                                                        "vocab": 100, "notes": []})), \
                mock.patch.object(Q, "token_ids", side_effect=lambda _tok, text: stub_ids(text)), \
                contextlib.redirect_stdout(io.StringIO()):
            return Q.main(argv)

    def test_a_pinned_created_makes_two_manifests_byte_identical(self):
        self.assertEqual(self.prepare(self.root / "one", "2026-12-27T21:55:40+0100"), 0)
        self.assertEqual(self.prepare(self.root / "two", "2026-12-27T21:55:40+0100"), 0)
        self.assertEqual((self.root / "one" / "chunks.json").read_bytes(),
                         (self.root / "two" / "chunks.json").read_bytes())

    def test_without_created_the_manifest_carries_a_timestamp(self):
        self.assertEqual(self.prepare(self.root / "three", None), 0)
        payload = json.loads((self.root / "three" / "chunks.json").read_text(encoding="utf-8"))
        self.assertTrue(payload["created"])
        self.assertNotEqual(payload["created"], "2026-12-27T21:55:40+0100")

    def test_the_pinned_created_is_the_one_written(self):
        self.assertEqual(self.prepare(self.root / "four", "1999-01-01T00:00:00+0000"), 0)
        payload = json.loads((self.root / "four" / "chunks.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["created"], "1999-01-01T00:00:00+0000")


class Arguments(unittest.TestCase):
    def parse(self, argv):
        with quiet():
            return Q.parse_args(argv)

    def bad(self, argv):
        with quiet(), self.assertRaises(SystemExit) as caught:
            Q.parse_args(argv)
        self.assertEqual(caught.exception.code, 2)

    def test_a_mode_is_required(self):
        self.bad([])
        self.bad(["--out", "x"])

    def test_dry_run_belongs_to_run(self):
        self.bad(["--prepare", "--dry-run", "--gguf", "g.gguf"])

    def test_prepare_needs_a_tokenizer(self):
        with mock.patch.dict(os.environ, {"NEMOCHONK_GGUF": "", "NEMOCHONK_TOKENIZER_DIR": ""}):
            self.bad(["--prepare"])
            self.bad(["--prepare", "--chunk-file", "pinned.json"])
        self.assertTrue(self.parse(["--prepare", "--gguf", "g.gguf"]).prepare)
        self.assertTrue(self.parse(["--prepare", "--tokenizer-dir", "tok"]).prepare)

    def test_chunk_and_prompt_sizes_are_checked(self):
        self.bad(["--prepare", "--gguf", "g.gguf", "--chunk-tokens", "64", "--prompt-tokens", "64"])
        self.bad(["--prepare", "--gguf", "g.gguf", "--num-chunks", "0"])
        self.bad(["--prepare", "--gguf", "g.gguf", "--chunk-tokens", "0"])

    def test_run_needs_an_existing_manifest(self):
        self.bad(["--run"])
        self.bad(["--run", "--manifest", "/nonexistent/chunks.json"])

    def test_gpu_ids_must_be_card_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "chunks.json"
            manifest.write_text("{}", encoding="utf-8")
            self.bad(["--run", "--manifest", str(manifest), "--gpu-ids", "a,b"])
            self.assertTrue(self.parse(["--run", "--manifest", str(manifest), "--gpu-ids", "0,1"]).run)

    def test_a_dry_run_needs_no_probe_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "chunks.json"
            manifest.write_text(json.dumps({"chunks": [{"id": "c", "off": 1, "rows": 1,
                                                       "ids_file": "c.ids.txt", "targets": [3]}]}),
                                encoding="utf-8")
            (Path(tmp) / "c.ids.txt").write_bytes(Q.ids_line([1, 2, 3]))
            args = self.parse(["--run", "--manifest", str(manifest), "--probe-bin", str(Path(tmp) / "nope"),
                               "--dry-run", "--out", str(Path(tmp) / "arm")])
        self.assertTrue(args.dry_run)
        self.assertFalse(Path(args.probe_bin).exists())

    def test_compare_needs_two_existing_directories(self):
        self.bad(["--compare"])
        self.bad(["--compare", "--ref-dir", "/nonexistent", "--run-dir", "/nonexistent"])
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            a.mkdir()
            b.mkdir()
            self.assertTrue(self.parse(["--compare", "--ref-dir", str(a), "--run-dir", str(b)]).compare)

    def test_bars_cannot_be_negative(self):
        with tempfile.TemporaryDirectory() as tmp:
            for side in ("ref", "run"):
                (Path(tmp) / side).mkdir()
            base = ["--compare", "--ref-dir", str(Path(tmp) / "ref"), "--run-dir", str(Path(tmp) / "run")]
            self.bad(base + ["--dppl", "-1"])
            self.bad(base + ["--kl-p99", "-0.5"])

    def test_the_defaults_are_the_operator_regime(self):
        with tempfile.TemporaryDirectory() as tmp:
            for side in ("ref", "run"):
                (Path(tmp) / side).mkdir()
            args = self.parse(["--compare", "--ref-dir", str(Path(tmp) / "ref"), "--run-dir", str(Path(tmp) / "run")])
        self.assertEqual((args.dppl, args.kl_mean, args.kl_p99, args.top1), (0.5, 0.02, 1.0, 99.0))
        self.assertEqual((args.num_chunks, args.chunk_tokens, args.prompt_tokens, args.topk),
                         (8, 1024, 512, 256))


class ResolveJobs(unittest.TestCase):
    def test_a_run_manifest_supplies_the_spans(self):
        with tempfile.TemporaryDirectory() as tmp:
            arm = Path(tmp)
            (arm / "run_manifest.json").write_text(json.dumps({"jobs": [
                {"id": "chunk-00", "off": 3, "rows": 4, "ids_path": "x", "targets": [1, 2, 3, 4]}]}),
                encoding="utf-8")
            jobs, source = Q.resolve_jobs(None, (str(arm),))
        self.assertIn("run_manifest.json", source)
        self.assertEqual(Q.job_targets(jobs["chunk-00"]), [1, 2, 3, 4])

    def test_no_jobs_anywhere_is_a_clear_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit):
                Q.resolve_jobs(None, (tmp,))

    def test_targets_are_read_from_an_ids_file_when_not_inline(self):
        with tempfile.TemporaryDirectory() as tmp:
            ids = Path(tmp) / "a.ids.txt"
            ids.write_bytes(Q.ids_line([9, 8, 7, 6, 5, 4]))
            job = {"id": "a", "off": 2, "rows": 3, "ids_path": str(ids)}
            self.assertEqual(Q.job_targets(job), [6, 5, 4])


if __name__ == "__main__":
    unittest.main()