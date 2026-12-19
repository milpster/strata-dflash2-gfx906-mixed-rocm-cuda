import json
import unittest
from dataclasses import replace
from hashlib import sha256

from attribution_fixture import Attempt, Extent, LineObservation, ReplayLogs, RequestEvidence, attribute_replay
from warm_repeat import Engine, FixtureError, PINS, compare_replay


REQUEST = json.dumps({
    "model": "fixture-ud-iq3xxs", "messages": [{"role": "user", "content": "Fixed prompt."}],
    "seed": 123, "temperature": 0, "max_tokens": 5, "stream": False,
    "chat_template_kwargs": {"enable_thinking": False},
}, sort_keys=True).encode()
ENGINE = Engine(pid=42, start_ticks=100, pins=PINS)
WAIT_TICKS = 5


def response(count=2, finish="stop", details=None):
    return json.dumps({
        "choices": [{"index": 0, "finish_reason": finish}],
        "usage": {"prompt_tokens": 12, "completion_tokens": count,
                  "prompt_tokens_details": {"cached_tokens": 0} if details is None else details},
    }).encode()


def done_line(cancel="False", count=2, finish="stop"):
    return f"[strata] done: {count} tokens in 1 s (2.0 tok/s) ({finish}, cancel={cancel})\n".encode()


def summary_line(count=2, reused=0, read=12, suffix=""):
    return (f"strata serve: prompt 12 tokens = {reused} reused + {read} read in 10 ms (1200.0 tok/s), "
            f"{count} generated in 100 ms (20.0 tok/s), drafts accepted 0 of 0, 0 checkpoints{suffix}\n").encode()


def fixture(*, last_tokens=None, last_server=None, last_engine=None):
    requests = []
    tokens = server = engine = b""
    for i, role in enumerate(("warmup", "repeat1", "repeat2")):
        request_id = f"fixture-{i}"
        start = 110 + 20 * i
        raw = b"T 4\nT 5\n" if i == 0 else b"T 1\nT 23\n"
        done = done_line()
        summary = summary_line(suffix=" helper=reqs=12 rows=20 bytes=100 timeouts=0 fallbacks=0")
        if i == 2:
            raw = raw if last_tokens is None else last_tokens
            done = done if last_server is None else last_server
            summary = summary if last_engine is None else last_engine
        diagnostic = b"strata serve: diagnostic\n"
        requests.append(RequestEvidence(
            role=role, request_id=request_id, nonce=f"nonce-{i}", request=REQUEST, started=start,
            response_at=start + 4, closed_at=start + 10, before=ENGINE, after=ENGINE,
            http_status=200, response=response(), effective_cap=5, engine_passes=1,
            tokens=Extent(len(tokens), len(tokens) + len(raw)),
            server=Extent(len(server), len(server) + len(done)),
            engine=Extent(len(engine), len(engine) + len(diagnostic) + len(summary)),
            done=LineObservation(request_id, len(server), start + 3),
            summary=LineObservation(request_id, len(engine) + len(diagnostic), start + 9),
        ))
        tokens += raw
        server += done
        engine += diagnostic + summary
    return tuple(requests), ReplayLogs(tokens, server, engine)


def clean_ledger(requests):
    return tuple(Attempt(nonce=r.nonce, engine=ENGINE, ordinal=1, disposition="ok") for r in requests)


def attribute(requests, logs, attempts=None):
    return attribute_replay(REQUEST, 12, requests, logs, summary_wait_ticks=WAIT_TICKS,
                                attempts=clean_ledger(requests) if attempts is None else attempts)


def change_last(requests, **changes):
    return (*requests[:-1], replace(requests[-1], **changes))


class AttributionTests(unittest.TestCase):
    def test_good_sequence_waits_for_summary_at_bound_and_uses_existing_comparator(self):
        requests, logs = fixture()
        records = attribute(requests, logs)
        result = compare_replay(REQUEST, 12, records, logs.tokens)
        self.assertTrue(result.matches)
        self.assertEqual(result.warmup.ids, (4, 5))
        self.assertEqual(result.left.ids, (1, 23))
        self.assertEqual(result.right.raw_sha256, sha256(b"T 1\nT 23\n").hexdigest())
        self.assertEqual(records[-1].ended, requests[-1].closed_at)
        self.assertEqual(records[-1].finish, "stop")

    def test_missing_late_or_misattributed_summary(self):
        requests, logs = fixture()
        summary = requests[-1].summary
        cases = (
            (replace(summary, seen_at=summary.seen_at + 1), "wait bound"),
            (replace(summary, seen_at=requests[-1].closed_at + 1), "outside request"),
            (replace(summary, request_id=requests[1].request_id), "misattributed"),
            (replace(summary, offset=requests[1].summary.offset), "misattributed"),
        )
        for observation, error in cases:
            with self.subTest(observation=observation), self.assertRaisesRegex(FixtureError, error):
                attribute(change_last(requests, summary=observation), logs)
        requests, logs = fixture(last_engine=b"")
        with self.assertRaisesRegex(FixtureError, "expected one engine summary"):
            attribute(requests, logs)

    def test_previous_request_must_close_before_next_starts(self):
        requests, logs = fixture()
        with self.assertRaisesRegex(FixtureError, "advanced before closing"):
            attribute(change_last(requests, started=requests[1].closed_at - 1), logs)

    def test_rejects_extra_drained_tokens_and_count_disagreements(self):
        for changes, error in (
            ({"last_tokens": b"T 1\nT 23\nT 9\n"}, "completion count mismatch"),
            ({"last_engine": summary_line(count=3)}, "engine and HTTP completion count"),
            ({"last_server": done_line(count=3)}, "server and HTTP finish or count"),
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(FixtureError, error):
                attribute(*fixture(**changes))

    def test_rejects_cancellation_even_if_http_finish_is_stop(self):
        for changes in ({"last_server": done_line(cancel="True", finish="cancel")},
                        {"last_server": done_line(cancel="True")},
                        {"last_engine": summary_line(suffix=" (cancelled)")}):
            with self.subTest(changes=changes), self.assertRaisesRegex(FixtureError, "cancelled"):
                attribute(*fixture(**changes))

    def test_rejects_ambiguous_or_incomplete_log_boundaries(self):
        for changes, error in (
            ({"last_server": done_line() * 2}, "expected one server completion"),
            ({"last_engine": summary_line() * 2}, "expected one engine summary"),
            ({"last_server": done_line()[:-1]}, "partial server log line"),
            ({"last_tokens": b"T 1\nT 23"}, "partial token line"),
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(FixtureError, error):
                attribute(*fixture(**changes))
        requests, logs = fixture()
        with self.assertRaisesRegex(FixtureError, "unassigned server or engine log bytes"):
            attribute(requests, replace(logs, engine=logs.engine + summary_line()))
        with self.assertRaisesRegex(FixtureError, "invalid server log boundaries"):
            attribute(change_last(requests, server=replace(requests[-1].server, begin=0)), logs)

    def test_missing_or_unequal_cache_evidence_is_refused(self):
        requests, logs = fixture()
        for details, error in (({}, "missing explicit usage"), ({"cached_tokens": False}, "invalid HTTP counts"),
                               ({"cached_tokens": 1}, "nonzero reuse")):
            with self.subTest(details=details), self.assertRaisesRegex(FixtureError, error):
                attribute(change_last(requests, response=response(details=details)), logs)
        with self.assertRaisesRegex(FixtureError, "full-read/zero-reuse"):
            attribute(*fixture(last_engine=summary_line(reused=1, read=11)))

    def test_rejects_unpinned_request_and_engine_evidence(self):
        requests, logs = fixture()
        for changes, error in (
            ({"request": REQUEST + b" "}, "request bytes differ"),
            ({"after": replace(ENGINE, start_ticks=101)}, "engine identity or pins changed"),
            ({"effective_cap": 4}, "effective cap changed"),
            ({"engine_passes": 2}, "multiple engine passes"),
            ({"http_status": 503}, "unsuccessful HTTP"),
            ({"response": response(finish="length")}, "server and HTTP finish"),
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(FixtureError, error):
                attribute(change_last(requests, **changes), logs)

    def test_attempt_ledger_accepts_one_unambiguous_attempt_per_request(self):
        requests, logs = fixture()
        self.assertEqual(len(attribute(requests, logs, clean_ledger(requests))), 3)

    def test_attempt_ledger_refuses_missing_or_ambiguous_attempt(self):
        requests, logs = fixture()
        base = clean_ledger(requests)
        for attempts, error in (
            (base[:-1], "no pre-send attempt"),
            (base[:-1] + (replace(base[-1], disposition="ambiguous"),),
             "does not show one unambiguous successful attempt"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(FixtureError, error):
                attribute(requests, logs, attempts)

    def test_attempt_ledger_refuses_failed_write_attempt(self):
        requests, logs = fixture()
        base = clean_ledger(requests)
        with self.assertRaisesRegex(FixtureError, "does not show one unambiguous successful attempt"):
            attribute(requests, logs, base[:-1] + (replace(base[-1], disposition="errored"),))

    def test_attempt_ledger_refuses_two_successful_sends_with_and_without_the_first_summary(self):
        requests, logs = fixture()
        base = clean_ledger(requests)
        last = requests[-1].nonce
        sends = base[:-1] + (Attempt(nonce=last, engine=ENGINE, ordinal=1, disposition="ok"),
                             Attempt(nonce=last, engine=ENGINE, ordinal=2, disposition="ok"))
        extra = summary_line(count=0)
        widened = (*requests[:-1], replace(requests[-1], engine=Extent(requests[-1].engine.begin,
                                                            requests[-1].engine.end + len(extra))))
        for used, logs_used in ((requests, logs),
                                (widened, ReplayLogs(logs.tokens, logs.server, logs.engine + extra))):
            with self.subTest(first_summary=len(logs_used.engine) > len(logs.engine)), \
                    self.assertRaisesRegex(FixtureError, "more than one pre-send attempt"):
                attribute(used, logs_used, sends)


    def test_attempt_ledger_refuses_foreign_or_orphan_or_misnumbered_entries(self):
        requests, logs = fixture()
        base = clean_ledger(requests)
        for attempts, error in (
            (base[:-1] + (replace(base[-1], engine=replace(ENGINE, pid=43)),),
             "attempt engine identity or pins changed"),
            (base + (Attempt(nonce="nonce-9", engine=ENGINE, ordinal=1, disposition="ok"),), "unclaimed"),
            (base[:-1] + (replace(base[-1], ordinal=2),), "not contiguous"),
            (base[:-1] + (replace(base[-1], disposition="unknown"),), "unknown attempt disposition"),
            (base[:-1] + (replace(base[-1], ordinal=True),), "ordinal is not an exact int"),
            (base[:-1] + (replace(base[-1], ordinal=1.0),), "ordinal is not an exact int"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(FixtureError, error):
                attribute(requests, logs, attempts)

    def test_attempt_ledger_refuses_missing_or_repeated_request_nonce(self):
        requests, logs = fixture()
        for change, error in (({"nonce": ""}, "missing or repeated request nonce"),
                              ({"nonce": requests[1].nonce}, "missing or repeated request nonce")):
            with self.subTest(change=change), self.assertRaisesRegex(FixtureError, error):
                attribute(change_last(requests, **change), logs)


if __name__ == "__main__":
    unittest.main()
