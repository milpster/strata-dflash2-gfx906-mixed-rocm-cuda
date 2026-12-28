"""Host-only checks for tools/nemochonk_benchmark_regime.py: no engine, no GPU, no network."""
import contextlib
import io
import json
import os
import sys
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nemochonk_benchmark_regime as R  # noqa: E402


def stub_count(text):
    return len(text) // 4


def cycle_record(cycle, prompt_tokens, cache_n, prompt_n, predicted_n, *, finish="length",
                 status=200, content="answer", completion=2000, rss=100, avail=500, error=""):
    return {"cycle": cycle, "http_status": status, "error": error,
            "expected_prompt_tokens": prompt_tokens,
            "chunk": {"tokens": 120000, "repeated": False,
                      "sha256": R.sha256_text(f"block-{cycle}"), "corpus": "stub"},
            "memory": {"max_rss_mib": rss, "min_avail_mib": avail},
            "response": {"content": content, "content_sha256": R.sha256_text(content) if content else None,
                         "reasoning_content": None, "reasoning_sha256": None,
                         "finish_reason": finish,
                         "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion,
                                   "total_tokens": prompt_tokens + completion, "cached_tokens": cache_n},
                         "timings": {"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": 1000.0,
                                     "prompt_per_second": 120.0, "predicted_n": predicted_n,
                                     "predicted_ms": 5000.0, "predicted_per_second": 40.0,
                                     "vram_hit_pct": 99.0, "mtp_accept_pct": 0.0}}}


def cold_ok():
    return [cycle_record(1, 120015, 0, 120015, 1999),
            cycle_record(2, 242015, 122015, 120000, 1999),
            cycle_record(3, 364015, 244015, 120000, 1999)]


class Chunking(unittest.TestCase):
    def distinct_text(self, lines=2000):
        """Lines that differ from each other, so a shifted block has a different digest."""
        return "".join(f"line {i:05d} filler words here\n" for i in range(lines))

    def test_exact_span_end_hits_the_target_and_prefers_a_line_end(self):
        text = "abc\n" * 200
        end = R.exact_span_end(text, 0, 10, stub_count)
        self.assertIsNotNone(end)
        self.assertEqual(stub_count(text[:end]), 10)
        self.assertEqual(text[end - 1], "\n")

    def test_exact_span_end_returns_none_when_the_corpus_is_too_short(self):
        self.assertIsNone(R.exact_span_end("abc\n" * 5, 0, 1000, stub_count))

    def test_exact_span_end_returns_the_first_offset_reaching_the_target(self):
        # stub_count quantizes to whole 4-character groups, so 7 tokens is the first 28 characters
        self.assertEqual(R.exact_span_end("abcdefgh" * 100, 0, 7, stub_count), 28)

    def test_build_chunks_are_exact_distinct_and_contiguous(self):
        text = self.distinct_text()
        chunks = R.build_chunks([("one", text)], 3, 100, stub_count)
        self.assertEqual(len(chunks), 3)
        self.assertEqual([c["tokens"] for c in chunks], [100, 100, 100])
        self.assertEqual(len({c["sha256"] for c in chunks}), 3)
        self.assertEqual([c["index"] for c in chunks], [0, 1, 2])
        self.assertFalse(any(c["repeated"] for c in chunks))
        self.assertTrue(all(c["corpus"] == "one" for c in chunks))
        for chunk in chunks:
            self.assertEqual(stub_count(chunk["text"]), 100)
            self.assertEqual(R.sha256_text(chunk["text"]), chunk["sha256"])
            self.assertEqual(chunk["text"], text[chunk["start"]:chunk["end"]])
        for earlier, later in zip(chunks, chunks[1:]):
            self.assertEqual(earlier["end"], later["start"])

    def test_build_chunks_moves_to_the_next_corpus_when_one_runs_out(self):
        sources = [("one", self.distinct_text(40)), ("two", "x" + self.distinct_text(2000))]
        chunks = R.build_chunks(sources, 3, 100, stub_count)
        self.assertEqual([c["corpus"] for c in chunks], ["one", "one", "two"])
        self.assertEqual(len({c["sha256"] for c in chunks}), 3)
        self.assertFalse(any(c["repeated"] for c in chunks))

    def test_build_chunks_repeats_and_says_so_when_the_corpora_run_out(self):
        short = R.build_chunks([("one", "abc\n" * 100)], 3, 100, stub_count)
        self.assertEqual([c["index"] for c in short], [0, 1, 2])
        self.assertEqual([c["repeated"] for c in short], [False, True, True])
        self.assertEqual(short[0]["sha256"], short[1]["sha256"])

    def test_build_chunks_refuses_a_corpus_that_cannot_hold_one_block(self):
        with self.assertRaises(SystemExit):
            R.build_chunks([("one", "abc\n" * 5)], 3, 100, stub_count)

    def test_read_chunk_file_accepts_text_and_path_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            block_path = Path(tmp) / "block.txt"
            block_path.write_text("gamma delta", encoding="utf-8")
            manifest = Path(tmp) / "chunks.json"
            manifest.write_text(json.dumps({"chunks": [
                "alpha beta", {"text": "epsilon zeta", "tokens": 7}, {"path": str(block_path)}]}),
                encoding="utf-8")
            chunks = R.read_chunk_file(str(manifest), stub_count)
            self.assertEqual([c["tokens"] for c in chunks], [2, 7, 2])
            self.assertEqual(chunks[2]["text"], "gamma delta")
            self.assertEqual(chunks[0]["sha256"], R.sha256_text("alpha beta"))
            self.assertEqual([c["index"] for c in chunks], [0, 1, 2])

    def test_a_pinned_sha256_is_verified_and_a_wrong_one_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good.json"
            good.write_text(json.dumps({"chunks": [
                {"text": "alpha beta", "tokens": 2, "sha256": R.sha256_text("alpha beta")}]}),
                encoding="utf-8")
            chunks = R.read_chunk_file(str(good), None)
            self.assertEqual(chunks[0]["sha256"], R.sha256_text("alpha beta"))
            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps({"chunks": [
                {"text": "alpha beta", "tokens": 2, "sha256": "0" * 64}]}), encoding="utf-8")
            with self.assertRaises(SystemExit):
                R.read_chunk_file(str(bad), None)

    def test_a_recorded_span_is_kept_for_the_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "chunks.json"
            manifest.write_text(json.dumps({"chunks": [
                {"text": "alpha beta", "tokens": 2, "span": [100, 110]},
                {"text": "gamma delta", "tokens": 2}]}), encoding="utf-8")
            chunks = R.read_chunk_file(str(manifest), None)
            self.assertEqual((chunks[0]["start"], chunks[0]["end"]), (100, 110))
            self.assertEqual((chunks[1]["start"], chunks[1]["end"]), (None, None))
    def test_read_chunk_file_needs_tokens_when_no_tokenizer_is_given(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "chunks.json"
            manifest.write_text(json.dumps({"chunks": ["alpha beta"]}), encoding="utf-8")
            with self.assertRaises(SystemExit):
                R.read_chunk_file(str(manifest), None)

class PromptEstimate(unittest.TestCase):
    def counter(self):
        return R.TokenCounter(lambda text: max(1, len(text.split())),
                              lambda text: 1, "stub", "nemochonk", 100)

    def test_the_settings_block_appears_only_for_a_kept_effort(self):
        messages = [{"role": "user", "content": "one two"}]
        # <s>[INST]<2 words>[/INST][THINK][/THINK]
        self.assertEqual(self.counter().prompt_tokens(messages, "none"), 1 + 1 + 2 + 1 + 2)
        # <s>[MODEL_SETTINGS]...[/MODEL_SETTINGS][INST]<2 words>[/INST]
        # <s> [MODEL_SETTINGS]...[/MODEL_SETTINGS] [INST] <2 words> [/INST]
        self.assertEqual(self.counter().prompt_tokens(messages, "low"), 1 + 1 + 1 + 2 + 1)

    def test_an_effort_of_none_still_adds_the_empty_think_block(self):
        messages = [{"role": "user", "content": "one two"}]
        self.assertEqual(self.counter().prompt_tokens(messages, None),
                         self.counter().prompt_tokens(messages, "none") - 2)

    def test_an_assistant_turn_carries_both_its_parts(self):
        messages = [{"role": "user", "content": "one"},
                    {"role": "assistant", "content": "two", "reasoning_content": "three four"},
                    {"role": "user", "content": "five"}]
        # <s> [INST] one [/INST] [THINK] three four [/THINK] two </s> [INST] five [/INST] [THINK][/THINK]
        self.assertEqual(self.counter().prompt_tokens(messages, "none"),
                         1 + 1 + 1 + 1 + 1 + 2 + 1 + 1 + 1 + 1 + 1 + 1 + 2)

    def test_an_assistant_turn_without_reasoning_has_no_think_block(self):
        with_reasoning = [{"role": "user", "content": "one"},
                          {"role": "assistant", "content": "two", "reasoning_content": "three"}]
        without = [{"role": "user", "content": "one"}, {"role": "assistant", "content": "two"}]
        self.assertEqual(self.counter().prompt_tokens(without, "none"),
                         self.counter().prompt_tokens(with_reasoning, "none") - 3)

    def test_a_real_token_count_is_additive_over_the_turns(self):
        counter = R.TokenCounter(lambda text: len(text.split()), lambda text: 1, "stub", "nemochonk", 100)
        chunks = [{"text": "a b c d e f"}, {"text": "g h i j k l"}, {"text": "m n o p q r"}]
        answers = [{"content": "first reply", "reasoning_content": None},
                   {"content": "second reply", "reasoning_content": "thought"}]
        first = counter.prompt_tokens(R.messages_for_cycle(chunks, answers, 0), "none")
        second = counter.prompt_tokens(R.messages_for_cycle(chunks, answers, 1), "none")
        third = counter.prompt_tokens(R.messages_for_cycle(chunks, answers, 2), "none")
        # <= each turn then costs exactly its block plus the delimiters introduced by that turn
        self.assertEqual(second - first, 6 + 2 + 1 + 2)
        self.assertEqual(third - second, 6 + (1 + 1 + 1 + 1 + 1 + 1) + 2 + 1 + 1 - 2)

class Gates(unittest.TestCase):
    def gates(self, cycles, **kwargs):
        kwargs.setdefault("infill_tokens", 120000)
        kwargs.setdefault("max_tokens", 2000)
        return R.evaluate_gates(cycles, **kwargs)

    def failed(self, cycles, **kwargs):
        return [g for g in self.gates(cycles, **kwargs) if not g["ok"]]

    def test_cold_then_reused_cycles_pass(self):
        summary = R.gate_summary(self.gates(cold_ok(), max_ctx=393216))
        self.assertTrue(summary["passed"], summary["failures"])
        self.assertEqual(summary["failed"], 0)

    def test_the_gate_set_covers_every_rule_of_the_regime(self):
        names = {g["gate"] for g in self.gates(cold_ok())}
        for expected in ("http_ok", "tokenizer_agreement", "usage_matches_timings",
                         "cold_first_prompt", "no_cold_reset", "prefix_continuity", "prompt_growth",
                         "new_tail_read", "generation_cap", "answer_present", "prompt_fits",
                         "memory_sampled", "block_size", "blocks_distinct"):
            self.assertIn(expected, names)

    def test_a_reset_on_cycle_two_fails_and_marks_the_leg_invalid(self):
        cycles = cold_ok()
        cycles[1] = cycle_record(2, 242015, 0, 242015, 1999)
        summary = R.gate_summary(self.gates(cycles))
        self.assertFalse(summary["passed"])
        failed = {g["gate"] for g in self.failed(cycles)}
        self.assertIn("no_cold_reset", failed)
        self.assertIn("prefix_continuity", failed)

    def test_a_cycle_that_reads_more_than_its_block_is_flagged(self):
        cycles = cold_ok()
        cycles[2]["response"]["timings"]["prompt_n"] = 244015
        cycles[2]["response"]["usage"]["prompt_tokens"] = 488030
        failed = {g["gate"] for g in self.failed(cycles)}
        self.assertIn("new_tail_read", failed)

    def test_a_clamped_generation_fails(self):
        cycles = cold_ok()
        cycles[0] = cycle_record(1, 120015, 0, 120015, 1500)
        failed = self.failed(cycles)
        self.assertEqual([g["gate"] for g in failed], ["generation_cap"])

    def test_a_stop_finish_is_allowed_below_the_cap(self):
        cycles = cold_ok()
        cycles[0] = cycle_record(1, 120015, 0, 120015, 120, finish="stop", completion=121)
        summary = R.gate_summary(self.gates(cycles))
        self.assertTrue(summary["passed"], summary["failures"])

    def test_an_http_error_fails_http_ok_and_skips_the_rest(self):
        cycles = [cycle_record(1, 0, 0, 0, 0, status=400, content="", completion=0, error="bad request")]
        gates = [g for g in self.gates(cycles) if g["cycle"] == 1]
        self.assertEqual([g["gate"] for g in gates], ["http_ok"])
        self.assertFalse(gates[0]["ok"])
        leg = [g for g in self.gates(cycles) if g["cycle"] == 0]
        self.assertEqual([g["gate"] for g in leg], ["blocks_distinct"])

    def test_a_prompt_over_the_context_fails_prompt_fits(self):
        failed = {g["gate"] for g in self.failed(cold_ok(), max_ctx=200000)}
        self.assertIn("prompt_fits", failed)

    def test_inconsistent_usage_and_timings_fail(self):
        cycles = cold_ok()
        cycles[0]["response"]["timings"]["prompt_n"] = 119999
        failed = {g["gate"] for g in self.failed(cycles)}
        self.assertIn("usage_matches_timings", failed)

    def test_an_estimate_far_from_the_engine_fails_tokenizer_agreement(self):
        cycles = cold_ok()
        cycles[0]["expected_prompt_tokens"] = 130000
        failed = {g["gate"] for g in self.failed(cycles)}
        self.assertIn("tokenizer_agreement", failed)

    def test_a_small_estimate_difference_is_recorded_not_failed(self):
        cycles = cold_ok()
        cycles[0]["expected_prompt_tokens"] = 120015 + 900
        failed = {g["gate"] for g in self.failed(cycles)}
        self.assertNotIn("tokenizer_agreement", failed)

    def test_the_tolerance_follows_the_argument(self):
        cycles = cold_ok()
        cycles[0]["expected_prompt_tokens"] = 120015 + 900
        failed = {g["gate"] for g in self.failed(cycles, tolerance=0.001)}
        self.assertIn("tokenizer_agreement", failed)

    def test_a_missing_estimate_fails_tokenizer_agreement(self):
        cycles = cold_ok()
        cycles[0]["expected_prompt_tokens"] = None
        failed = {g["gate"] for g in self.failed(cycles)}
        self.assertIn("tokenizer_agreement", failed)

    def test_a_block_of_the_wrong_size_fails(self):
        cycles = cold_ok()
        cycles[0]["chunk"]["tokens"] = 121990
        failed = {g["gate"] for g in self.failed(cycles)}
        self.assertIn("block_size", failed)

    def test_repeated_blocks_fail_unless_they_are_allowed(self):
        cycles = cold_ok()
        for record in cycles:
            record["chunk"]["sha256"] = "same"
        self.assertIn("blocks_distinct", {g["gate"] for g in self.failed(cycles)})
        allowed = self.gates(cycles, allow_repeated_blocks=True)
        self.assertTrue(R.gate_summary(allowed)["passed"])

    def test_missing_memory_fails(self):
        cycles = cold_ok()
        cycles[0]["memory"] = {"max_rss_mib": 0, "min_avail_mib": None}
        failed = {g["gate"] for g in self.failed(cycles)}
        self.assertIn("memory_sampled", failed)

    def test_within_needs_a_positive_expectation(self):
        self.assertTrue(R.within(100, 100, 0.01))
        self.assertTrue(R.within(100.5, 100, 0.01))
        self.assertFalse(R.within(102, 100, 0.01))
        self.assertFalse(R.within(None, 100, 0.01))
        self.assertFalse(R.within(100, None, 0.01))
        self.assertFalse(R.within(100, 0, 0.01))

class RequestBodies(unittest.TestCase):
    def test_body_pins_sampling_and_reasoning(self):
        body = R.build_body([{"role": "user", "content": "x"}], max_tokens=2000, temperature=0.0,
                            seed=1, reasoning_effort="none", stream=False)
        self.assertEqual(body["max_tokens"], 2000)
        self.assertEqual(body["temperature"], 0.0)
        self.assertEqual(body["seed"], 1)
        self.assertFalse(body["stream"])
        self.assertEqual(body["reasoning_effort"], "none")
        self.assertEqual(body["chat_template_kwargs"],
                         {"enable_thinking": False, "reasoning_effort": "none"})
        self.assertNotIn("model", body)

    def test_body_leaves_out_thinking_kwargs_for_a_kept_effort(self):
        body = R.build_body([{"role": "user", "content": "x"}], max_tokens=10, temperature=0.0,
                            seed=1, reasoning_effort="low", stream=True, model="nemochonk")
        self.assertEqual(body["reasoning_effort"], "low")
        self.assertNotIn("chat_template_kwargs", body)
        self.assertEqual(body["model"], "nemochonk")
        self.assertTrue(body["stream"])

    def test_messages_are_cumulative_and_echo_the_answer_verbatim(self):
        chunks = [{"text": "block one"}, {"text": "block two"}, {"text": "block three"}]
        answers = [{"content": "first answer", "reasoning_content": "first thoughts"},
                   {"content": "second answer", "reasoning_content": None}]
        first = R.messages_for_cycle(chunks, answers, 0)
        self.assertEqual(first, [{"role": "user", "content": "block one"}])
        second = R.messages_for_cycle(chunks, answers, 1)
        self.assertEqual([m["role"] for m in second], ["user", "assistant", "user"])
        self.assertEqual(second[0]["content"], "block one")
        self.assertEqual(second[1]["content"], "first answer")
        self.assertEqual(second[1]["reasoning_content"], "first thoughts")
        self.assertEqual(second[2]["content"], "block two")
        third = R.messages_for_cycle(chunks, answers, 2)
        self.assertEqual([m["role"] for m in third], ["user", "assistant", "user", "assistant", "user"])
        self.assertEqual(third[3]["content"], "second answer")
        self.assertNotIn("reasoning_content", third[3])
        self.assertEqual(third[4]["content"], "block three")

    def test_an_empty_answer_still_goes_back_as_an_assistant_turn(self):
        chunks = [{"text": "a"}, {"text": "b"}]
        messages = R.messages_for_cycle(chunks, [{"content": None, "reasoning_content": None}], 1)
        self.assertEqual(messages[1], {"role": "assistant", "content": ""})


class ResponseParsing(unittest.TestCase):
    def test_fields_come_out_of_the_engine_body(self):
        body = {"model": "nemochonk", "choices": [{"message": {"role": "assistant", "content": "hello",
                                                              "reasoning_content": "why"},
                                                  "finish_reason": "length"}],
                "usage": {"prompt_tokens": 120015, "completion_tokens": 2000, "total_tokens": 122015,
                          "prompt_tokens_details": {"cached_tokens": 0}},
                "timings": {"cache_n": 0, "prompt_n": 120015, "prompt_ms": 1000.0, "predicted_n": 1999,
                            "predicted_ms": 5000.0, "predicted_per_second": 40.0, "vram_hit_pct": 99.0,
                            "mtp_accept_pct": 0.0}}
        fields = R.response_fields(body)
        self.assertEqual(fields["content"], "hello")
        self.assertEqual(fields["reasoning_content"], "why")
        self.assertEqual(fields["content_sha256"], R.sha256_text("hello"))
        self.assertEqual(fields["finish_reason"], "length")
        self.assertEqual(fields["usage"]["cached_tokens"], 0)
        self.assertEqual(fields["timings"]["predicted_n"], 1999)

    def test_fields_of_a_missing_body_are_empty(self):
        fields = R.response_fields(None)
        self.assertIsNone(fields["content"])
        self.assertEqual(fields["timings"], {})


class FakeResponse:
    def __init__(self, lines, status=200):
        self.lines = lines
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        return iter(self.lines)

    def read(self):
        return b"".join(self.lines)


class Http(unittest.TestCase):
    def test_stream_accumulates_deltas_and_takes_timings_from_the_last_event(self):
        events = [
            b'data: {"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}\n\n',
            b'data: {"choices":[{"index":0,"delta":{"reasoning_content":"think "},"finish_reason":null}]}\n\n',
            b'data: {"choices":[{"index":0,"delta":{"content":"hello "},"finish_reason":null}]}\n\n',
            b'data: {"choices":[{"index":0,"delta":{"content":"world"},"finish_reason":"length"}],'
            b'"usage":{"prompt_tokens":10,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":0}},'
            b'"timings":{"cache_n":0,"prompt_n":10,"predicted_n":1}}\n\n',
            b"data: [DONE]\n\n",
        ]
        with mock.patch("urllib.request.urlopen", return_value=FakeResponse(events)):
            status, body, error, wall, ttft = R.post_stream("http://127.0.0.1:1/v1/chat/completions",
                                                            {"messages": []}, 5.0)
        self.assertEqual(status, 200)
        self.assertEqual(error, "")
        self.assertIsNotNone(ttft)
        self.assertGreaterEqual(wall, 0.0)
        fields = R.response_fields(body)
        self.assertEqual(fields["content"], "hello world")
        self.assertEqual(fields["reasoning_content"], "think ")
        self.assertEqual(fields["finish_reason"], "length")
        self.assertEqual(fields["usage"]["prompt_tokens"], 10)
        self.assertEqual(fields["timings"]["predicted_n"], 1)

    def test_post_json_reports_an_http_error_body(self):
        error = urllib.error.HTTPError("http://x", 400, "Bad Request", {},
                                       io.BytesIO(b'{"error":{"message":"Prompt exceeds configured max_ctx"}}'))
        with mock.patch("urllib.request.urlopen", side_effect=error):
            status, body, text, wall = R.post_json("http://127.0.0.1:1/v1/chat/completions", {}, 5.0)
        self.assertEqual(status, 400)
        self.assertIsNone(body)
        self.assertIn("max_ctx", text)

    def test_post_json_reports_a_connection_failure(self):
        with mock.patch("urllib.request.urlopen", side_effect=OSError("refused")):
            status, body, text, wall = R.post_json("http://127.0.0.1:1/v1/chat/completions", {}, 5.0)
        self.assertEqual(status, 0)
        self.assertIn("refused", text)

    def test_health_url_strips_the_chat_path(self):
        self.assertEqual(R.health_url("http://127.0.0.1:8010"), "http://127.0.0.1:8010/health")
        self.assertEqual(R.health_url("http://127.0.0.1:8010/v1/chat/completions"),
                         "http://127.0.0.1:8010/health")
        self.assertEqual(R.endpoint("http://127.0.0.1:8010"), "http://127.0.0.1:8010/v1/chat/completions")


class MemorySampler(unittest.TestCase):
    def fake_proc(self, root: Path, pid: int, hwm_kib: int, avail_kib: int, swap_total: int, swap_free: int):
        (root / str(pid)).mkdir(parents=True, exist_ok=True)
        (root / str(pid) / "status").write_text(
            f"Name:\tstrata-nemochonk\nVmHWM:\t{hwm_kib} kB\nVmRSS:\t{hwm_kib // 2} kB\n", encoding="utf-8")
        (root / "meminfo").write_text(
            f"MemTotal:       65536000 kB\nMemAvailable:   {avail_kib} kB\n"
            f"SwapTotal:      {swap_total} kB\nSwapFree:       {swap_free} kB\n", encoding="utf-8")

    def test_parsers_read_the_fields_the_report_needs(self):
        self.assertEqual(R.parse_status("VmHWM:\t2048 kB\nVmRSS:\t1024 kB\n"),
                         {"vmhwm_mib": 2, "vmrss_mib": 1})
        info = R.parse_meminfo("MemAvailable:   1048576 kB\nSwapTotal:      2097152 kB\nSwapFree:       1048576 kB\n")
        self.assertEqual(info, {"min_avail_mib": 1024, "swap_used_mib": 1024, "swap_total_mib": 2048})
        self.assertEqual(R.parse_vram_used("16106127360\n"), 15360)

    def test_sampler_takes_the_peak_over_several_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "proc"
            drm = Path(tmp) / "drm"
            (drm / "card0" / "device").mkdir(parents=True)
            (drm / "card1" / "device").mkdir(parents=True)
            (drm / "card0" / "device" / "mem_info_vram_used").write_text(str(2 * 1024 ** 3), encoding="utf-8")
            (drm / "card1" / "device" / "mem_info_vram_used").write_text(str(1 * 1024 ** 3), encoding="utf-8")
            self.fake_proc(root, 4242, 1024 * 1024, 8 * 1024 * 1024, 4 * 1024 * 1024, 4 * 1024 * 1024)
            sampler = R.MemSampler(4242, proc_root=str(root),
                                   drm_pattern=str(drm / "card*" / "device" / "mem_info_vram_used"),
                                   interval=0.01, reset=False, nvidia=False)
            sampler.sample_once()
            self.assertEqual(sampler.max_rss_mib, 1024)
            self.assertEqual(sampler.min_avail_mib, 8192)
            self.assertEqual(sampler.max_swap_used_mib, 0)
            self.assertEqual(sampler.max_vram_mib, {"card0": 2048, "card1": 1024})
            self.fake_proc(root, 4242, 2048 * 1024, 4 * 1024 * 1024, 4 * 1024 * 1024, 1 * 1024 * 1024)
            (drm / "card0" / "device" / "mem_info_vram_used").write_text(str(3 * 1024 ** 3), encoding="utf-8")
            sampler.sample_once()
            record = sampler.record()
            self.assertEqual(record["max_rss_mib"], 2048)
            self.assertEqual(record["min_avail_mib"], 4096)
            self.assertEqual(record["max_swap_used_mib"], 3072)
            self.assertEqual(record["max_vram_mib"]["card0"], 3072)
            self.assertEqual(record["samples"], 2)
            self.assertEqual(record["errors"], [])

    def test_sampler_resets_the_peak_rss_mark_when_it_can(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "proc"
            self.fake_proc(root, 77, 512 * 1024, 4 * 1024 * 1024, 0, 0)
            (root / "77" / "clear_refs").write_text("", encoding="utf-8")
            sampler = R.MemSampler(77, proc_root=str(root), drm_pattern=str(Path(tmp) / "none*"),
                                   interval=0.01, reset=True, nvidia=False)
            sampler.start()
            time.sleep(0.05)
            sampler.stop()
            self.assertTrue(sampler.rss_reset_ok)
            self.assertEqual((root / "77" / "clear_refs").read_text(encoding="utf-8"), "5")
            self.assertGreaterEqual(sampler.samples, 1)

    def test_sampler_records_a_missing_process_without_raising(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "proc"
            root.mkdir()
            (root / "meminfo").write_text("MemAvailable: 1048576 kB\n", encoding="utf-8")
            sampler = R.MemSampler(999999, proc_root=str(root), drm_pattern=str(Path(tmp) / "none*"),
                                   interval=0.01, reset=False, nvidia=False)
            sampler.sample_once()
            record = sampler.record()
            self.assertEqual(record["max_rss_mib"], 0)
            self.assertEqual(record["min_avail_mib"], 1024)
            self.assertTrue(any("status" in e for e in record["errors"]))


class EngineLog(unittest.TestCase):
    def test_slice_returns_only_nc_http_lines_and_strips_null_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "engine.log"
            log.write_bytes(b"boot line\n[nc-http] req 1\x00 ok\nnoise\n[nc-http] req 2 done\n")
            lines, offset = R.read_log_slice(str(log), 0)
            self.assertEqual(lines, ["[nc-http] req 1 ok", "[nc-http] req 2 done"])
            self.assertEqual(offset, log.stat().st_size)
            more, offset2 = R.read_log_slice(str(log), offset)
            self.assertEqual(more, [])
            self.assertEqual(offset2, offset)

    def test_a_missing_log_is_not_an_error(self):
        lines, offset = R.read_log_slice("/nonexistent/engine.log", 12)
        self.assertEqual(lines, [])
        self.assertEqual(offset, 12)


class TokenizerLoading(unittest.TestCase):
    """The block counter must be the NemoChonk rule, whatever name the GGUF uses for it."""

    def fake_tokenizer_module(self, kinds):
        module = mock.MagicMock()
        module.pre_tokenizer_kind.side_effect = lambda name: kinds.get(name)
        return module

    def test_both_names_the_gguf_may_carry_are_accepted(self):
        module = self.fake_tokenizer_module({"nemochonk": "nemochonk", "tekken-num3": "nemochonk"})
        with mock.patch.object(R, "_load_module", return_value=module):
            self.assertIs(R._strata_tokenizer(), module)

    def test_a_file_without_the_rule_is_refused(self):
        module = self.fake_tokenizer_module({})
        with mock.patch.object(R, "_load_module", return_value=module):
            with self.assertRaises(SystemExit):
                R._strata_tokenizer()

    def test_a_file_that_maps_a_name_to_another_rule_is_refused(self):
        module = self.fake_tokenizer_module({"nemochonk": "nemochonk", "tekken-num3": "qwen35"})
        with mock.patch.object(R, "_load_module", return_value=module):
            with self.assertRaises(SystemExit):
                R._strata_tokenizer()

    def test_a_file_that_cannot_classify_the_name_is_refused(self):
        module = mock.MagicMock()
        module.pre_tokenizer_kind.side_effect = ValueError("unknown pre-tokenizer")
        with mock.patch.object(R, "_load_module", return_value=module):
            with self.assertRaises(SystemExit):
                R._strata_tokenizer()

    def test_the_live_tokenizer_file_carries_the_rule_under_both_names(self):
        module = R._strata_tokenizer()
        self.assertEqual(module.pre_tokenizer_kind("nemochonk"), "nemochonk")
        self.assertEqual(module.pre_tokenizer_kind("tekken-num3"), "nemochonk")

    def test_a_gguf_without_a_pre_key_gets_no_note(self):
        holder = {}
        meta = {"tokenizer.ggml.tokens": ["a"], "tokenizer.ggml.merges": ["a a"]}
        fake_gguf = mock.MagicMock()
        fake_gguf.GGUFFile.return_value.metadata = meta
        fake_st = mock.MagicMock()
        fake_st.Tokenizer.return_value = mock.MagicMock(pre="nemochonk", tokens=["a"],
                                                        encode=lambda *a, **k: [1])
        with mock.patch.object(R, "_gguf_reader", return_value=fake_gguf), \
                mock.patch.object(R, "_strata_tokenizer", return_value=fake_st):
            counter = R.load_tokenizer_counter(gguf="model.gguf")
        self.assertEqual(counter.notes, [])
        self.assertEqual(counter.pre, "nemochonk")

    def test_a_gguf_that_names_tekken_num3_gets_one_note(self):
        meta = {"tokenizer.ggml.tokens": ["a"], "tokenizer.ggml.merges": ["a a"],
                "tokenizer.ggml.pre": "tekken-num3"}
        fake_gguf = mock.MagicMock()
        fake_gguf.GGUFFile.return_value.metadata = meta
        fake_st = mock.MagicMock()
        fake_st.Tokenizer.return_value = mock.MagicMock(tokens=["a"], encode=lambda *a, **k: [1])
        with mock.patch.object(R, "_gguf_reader", return_value=fake_gguf), \
                mock.patch.object(R, "_strata_tokenizer", return_value=fake_st):
            counter = R.load_tokenizer_counter(gguf="model.gguf")
        self.assertEqual(counter.pre, "tekken-num3")
        self.assertEqual(len(counter.notes), 1)
        self.assertIn("tekken-num3", counter.notes[0])
        # the rule asked for is the file's own name, not a rewritten one
        self.assertEqual(fake_st.Tokenizer.call_args[0][3], "tekken-num3")

class DryRunAndRun(unittest.TestCase):
    BLOCK_TOKENS = 500

    def chunk_file(self, tmp: Path, tokens=None) -> Path:
        """Blocks of BLOCK_TOKENS one-word tokens each, so the stub count is exactly the block size.

        The size matters: cycle 2's new tail is the block plus the template's own delimiters, so a
        block that is only a few tokens long cannot sit inside the 1% agreement window.
        """
        tokens = tokens or (self.BLOCK_TOKENS,) * 3
        manifest = tmp / "chunks.json"
        manifest.write_text(json.dumps({"chunks": [
            {"text": " ".join(f"w{i}_{j}" for j in range(count)), "tokens": count}
            for i, count in enumerate(tokens)]}), encoding="utf-8")
        return manifest

    def stub_counter(self):
        return R.TokenCounter(lambda text: len(text.split()), lambda text: 1, "stub", "nemochonk", 100)

    def responses(self, blocks, counter, reset_at=()):
        """One engine answer per cycle, self-consistent with the offline estimate.

        `reset_at` names the cycles that come back with cache_n 0, the reset failure a leg must
        catch; every other cycle after the first reports the whole previous prompt as cached.
        """
        answers, out, previous = [], [], None
        for index, block in enumerate(blocks):
            expected = counter.prompt_tokens(R.messages_for_cycle(blocks, answers, index), "none")
            cache_n = 0 if index == 0 or (index + 1) in reset_at else previous
            out.append((200, {"choices": [{"message": {"role": "assistant", "content": "ok"},
                                          "finish_reason": "length"}],
                              "usage": {"prompt_tokens": expected, "completion_tokens": 2000,
                                        "total_tokens": expected + 2000,
                                        "prompt_tokens_details": {"cached_tokens": cache_n}},
                              "timings": {"cache_n": cache_n, "prompt_n": expected - cache_n,
                                          "prompt_ms": 1000.0, "predicted_n": 1999,
                                          "predicted_ms": 5000.0, "predicted_per_second": 40.0}},
                         "", 1.0))
            answers.append({"content": "ok", "reasoning_content": None})
            previous = expected
        return out

    def main(self, argv, counter, health=(200, {"max_ctx": 393216}, "", 0.0), responses=None):
        fake_sampler = mock.MagicMock()
        # threading.Thread.start() returns None, so the fake must too: it used to hand the sampler back, which
        # hid the cycle writing the start() result into the variable it later stops.
        fake_sampler.start.return_value = None
        fake_sampler.stop.return_value = fake_sampler
        fake_sampler.record.return_value = {"max_rss_mib": 100, "min_avail_mib": 500,
                                            "max_swap_used_mib": 0, "max_vram_mib": {"card0": 1024}}
        patches = [mock.patch.object(R, "get_health", return_value=health),
                   mock.patch.object(R, "MemSampler", return_value=fake_sampler),
                   mock.patch.object(R, "load_tokenizer_counter", return_value=counter)]
        if responses is None:
            patches.append(mock.patch.object(R, "post_json",
                                             side_effect=AssertionError("no request expected")))
        else:
            patches.append(mock.patch.object(R, "post_json", side_effect=responses))
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
            return R.main(argv), stdout.getvalue()

    def test_dry_run_prints_the_plan_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = self.chunk_file(Path(tmp))
            out_dir = Path(tmp) / "out"
            with mock.patch.object(R, "load_tokenizer_counter", return_value=self.stub_counter()), \
                    mock.patch("urllib.request.urlopen",
                               side_effect=AssertionError("no network in dry run")):
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    code = R.main(["--dry-run", "--chunk-file", str(manifest), "--engine-pid", "0",
                                   "--out-dir", str(out_dir)])
            self.assertEqual(code, 0)
            self.assertIn("dry run", stdout.getvalue())
            self.assertIn(str(self.BLOCK_TOKENS), stdout.getvalue())
            self.assertFalse(out_dir.exists())

    def test_a_missing_engine_pid_is_refused_outside_dry_run(self):
        with self.assertRaises(SystemExit):
            R.parse_args(["--engine-pid", "999999"])

    def test_three_clean_cycles_pass_and_write_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = self.chunk_file(Path(tmp))
            out_dir = Path(tmp) / "out"
            counter = self.stub_counter()
            blocks = R.read_chunk_file(str(manifest), counter)
            code, stdout = self.main(["--chunk-file", str(manifest), "--engine-pid", str(os.getpid()),
                                     "--out-dir", str(out_dir), "--no-nvidia-smi",
                                     "--infill-tokens", str(self.BLOCK_TOKENS), "--require-gates"],
                                    counter, responses=self.responses(blocks, counter))
            self.assertEqual(code, 0, stdout)
            records = json.loads((out_dir / "records.json").read_text(encoding="utf-8"))
            self.assertEqual(len(records["cycles"]), 3)
            self.assertTrue(records["summary"]["passed"], records["summary"]["failures"])
            self.assertEqual(records["cycles"][1]["response"]["timings"]["cache_n"],
                             records["cycles"][0]["expected_prompt_tokens"])
            self.assertEqual([m["role"] for m in records["cycles"][2]["request"]["messages"]],
                             ["user", "assistant", "user", "assistant", "user"])
            self.assertEqual(records["run"]["max_ctx"], 393216)
            self.assertEqual(records["plan"]["distinct_blocks"], 3)
            self.assertEqual(records["cycles"][2]["request"]["messages"][1]["reasoning_chars"], 0)

    def test_a_reset_cycle_fails_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = self.chunk_file(Path(tmp))
            out_dir = Path(tmp) / "out"
            counter = self.stub_counter()
            blocks = R.read_chunk_file(str(manifest), counter)
            code, _ = self.main(["--chunk-file", str(manifest), "--engine-pid", str(os.getpid()),
                                 "--out-dir", str(out_dir), "--no-nvidia-smi"],
                                counter, responses=self.responses(blocks, counter, reset_at=(2,)))
            self.assertEqual(code, 1)
            records = json.loads((out_dir / "records.json").read_text(encoding="utf-8"))
            self.assertFalse(records["summary"]["passed"])
            self.assertTrue(any("no_cold_reset" in f for f in records["summary"]["failures"]))

    def test_require_gates_stops_at_the_first_failing_cycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = self.chunk_file(Path(tmp))
            out_dir = Path(tmp) / "out"
            counter = self.stub_counter()
            blocks = R.read_chunk_file(str(manifest), counter)
            responses = self.responses(blocks, counter, reset_at=(1,))
            code, _ = self.main(["--chunk-file", str(manifest), "--engine-pid", str(os.getpid()),
                                 "--out-dir", str(out_dir), "--no-nvidia-smi", "--require-gates"],
                                counter, responses=responses)
            self.assertEqual(code, 1)
            records = json.loads((out_dir / "records.json").read_text(encoding="utf-8"))
            self.assertEqual(len(records["cycles"]), 1)

    def test_a_cycle_starts_and_stops_the_sampler_it_constructed(self):
        """A cycle must stop the sampler object it built, not what start() returned: Thread.start() is None."""
        with tempfile.TemporaryDirectory() as tmp:
            manifest = self.chunk_file(Path(tmp))
            out_dir = Path(tmp) / "out"
            counter = self.stub_counter()
            blocks = R.read_chunk_file(str(manifest), counter)
            sampler = mock.MagicMock()
            sampler.start.return_value = None
            sampler.record.return_value = {"max_rss_mib": 100, "min_avail_mib": 500,
                                           "max_swap_used_mib": 0, "max_vram_mib": {"card0": 1024}}
            with mock.patch.object(R, "get_health", return_value=(200, {"max_ctx": 393216}, "", 0.0)), \
                    mock.patch.object(R, "MemSampler", return_value=sampler) as factory, \
                    mock.patch.object(R, "load_tokenizer_counter", return_value=counter), \
                    mock.patch.object(R, "post_json", side_effect=self.responses(blocks, counter)):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    code = R.main(["--chunk-file", str(manifest), "--engine-pid", str(os.getpid()),
                                   "--out-dir", str(out_dir), "--no-nvidia-smi",
                                   "--infill-tokens", str(self.BLOCK_TOKENS), "--require-gates"])
            self.assertEqual(code, 0)
            self.assertEqual(factory.call_count, len(blocks))
            self.assertEqual(sampler.start.call_count, len(blocks))
            self.assertEqual(sampler.stop.call_count, len(blocks))
            records = json.loads((out_dir / "records.json").read_text(encoding="utf-8"))
            self.assertTrue(all(c["memory"]["max_rss_mib"] == 100 for c in records["cycles"]))

    def test_a_request_that_raises_still_stops_the_sampler(self):
        """An unexpected client failure must not leave the sampler thread running for the rest of the leg."""
        with tempfile.TemporaryDirectory() as tmp:
            manifest = self.chunk_file(Path(tmp))
            out_dir = Path(tmp) / "out"
            counter = self.stub_counter()
            sampler = mock.MagicMock()
            sampler.start.return_value = None
            with mock.patch.object(R, "get_health", return_value=(200, {"max_ctx": 393216}, "", 0.0)), \
                    mock.patch.object(R, "MemSampler", return_value=sampler), \
                    mock.patch.object(R, "load_tokenizer_counter", return_value=counter), \
                    mock.patch.object(R, "post_json", side_effect=RuntimeError("engine died mid-request")):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(RuntimeError):
                        R.main(["--chunk-file", str(manifest), "--engine-pid", str(os.getpid()),
                                "--out-dir", str(out_dir), "--no-nvidia-smi", "--cycles", "1"])
            self.assertEqual(sampler.stop.call_count, 1)

    def test_a_failed_health_check_does_not_stop_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = self.chunk_file(Path(tmp))
            out_dir = Path(tmp) / "out"
            counter = self.stub_counter()
            blocks = R.read_chunk_file(str(manifest), counter)
            code, _ = self.main(["--chunk-file", str(manifest), "--engine-pid", str(os.getpid()),
                                 "--out-dir", str(out_dir), "--no-nvidia-smi", "--cycles", "1",
                                 "--infill-tokens", str(self.BLOCK_TOKENS)],
                                counter, health=(0, None, "refused", 0.0),
                                responses=self.responses(blocks[:1], counter))
            records = json.loads((out_dir / "records.json").read_text(encoding="utf-8"))
            self.assertEqual(records["health"]["http_status"], 0)
            self.assertEqual(len(records["cycles"]), 1)
            self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()