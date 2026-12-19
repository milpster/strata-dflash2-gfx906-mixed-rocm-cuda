import json
import unittest
from dataclasses import replace
from hashlib import sha256

from backup_fixture import (
    MANIFEST, BackupEvidence, Binding, Receipt, SourceFile, Sync,
    manifest_bytes, simulate_restore_route, validate_backup,
)
from warm_repeat import Capture, Difference, Engine, FixtureError, PINS, compare_replay


BODY = {
    "model": "fixture-ud-iq3xxs",
    "messages": [{"role": "user", "content": "Fixed fixture prompt."}],
    "seed": 20261214,
    "temperature": 0,
    "max_tokens": 5,
    "top_p": 1,
    "stream": False,
    "chat_template_kwargs": {"enable_thinking": False},
}
REQUEST = json.dumps(BODY, sort_keys=True).encode()
ENGINE = Engine(pid=42, start_ticks=100, pins=PINS)
PROMPT_TOKENS = 12


def replay_fixture(warmup=(42,), left=(1, 23), right=(1, 23)):
    records = []
    log = b""
    for i, (role, ids) in enumerate(zip(("warmup", "repeat1", "repeat2"), (warmup, left, right))):
        raw = b"".join(f"T {token}\n".encode() for token in ids)
        records.append(Capture(
            role=role, request=REQUEST, started=110 + 10 * i, ended=115 + 10 * i,
            before=ENGINE, after=ENGINE, http_status=200,
            prompt_tokens=PROMPT_TOKENS, engine_read=PROMPT_TOKENS, api_reused=0, engine_reused=0,
            finish="stop", offset_before=len(log), offset_after=len(log) + len(raw),
            completion_tokens=len(ids), raw_sha256=sha256(raw).hexdigest(),
        ))
        log += raw
    return tuple(records), log


class WarmRepeatTests(unittest.TestCase):
    def test_same_ids_on_one_warm_engine(self):
        records, log = replay_fixture()
        result = compare_replay(REQUEST, PROMPT_TOKENS, records, log)
        self.assertTrue(result.matches)
        self.assertEqual(result.request_sha256, sha256(REQUEST).hexdigest())
        self.assertEqual(result.warmup.ids, (42,))
        self.assertEqual(result.left.ids, result.right.ids)
        self.assertEqual(result.left.count, 2)
        self.assertEqual(result.left.end, result.right.begin)
        self.assertEqual(result.right.end, len(log))
        self.assertEqual(result.right.raw_sha256, sha256(b"T 1\nT 23\n").hexdigest())
        self.assertEqual(result.right.finish, "stop")

    def test_first_differing_id_or_eof(self):
        cases = (((1, 24), Difference(2, 23, 24)),
                 ((1,), Difference(2, 23, None)),
                 ((1, 23, 3), Difference(3, None, 3)))
        for ids, difference in cases:
            with self.subTest(ids=ids):
                records, log = replay_fixture(right=ids)
                result = compare_replay(REQUEST, PROMPT_TOKENS, records, log)
                self.assertFalse(result.matches)
                self.assertEqual(result.first_difference, difference)

    def test_finish_mismatch_is_not_an_id_mismatch(self):
        ids = tuple(range(1, BODY["max_tokens"] + 1))
        records, log = replay_fixture(left=ids, right=ids)
        records = (*records[:2], replace(records[2], finish="length"))
        result = compare_replay(REQUEST, PROMPT_TOKENS, records, log)
        self.assertFalse(result.matches)
        self.assertIsNone(result.first_difference)
        self.assertEqual((result.left.finish, result.right.finish), ("stop", "length"))
        both_length = (records[0], replace(records[1], finish="length"), records[2])
        self.assertTrue(compare_replay(REQUEST, PROMPT_TOKENS, both_length, log).matches)

    def test_matching_repeats_over_max_tokens_are_refused(self):
        ids = tuple(range(1, BODY["max_tokens"] + 2))
        records, log = replay_fixture(left=ids, right=ids)
        with self.assertRaisesRegex(FixtureError, "completion count exceeds max_tokens: repeat1"):
            compare_replay(REQUEST, PROMPT_TOKENS, records, log)

    def test_matching_repeats_with_length_finish_below_max_tokens_are_refused(self):
        records, log = replay_fixture()
        records = (records[0], *(replace(record, finish="length") for record in records[1:]))
        with self.assertRaisesRegex(FixtureError, "length finish requires max_tokens: repeat1"):
            compare_replay(REQUEST, PROMPT_TOKENS, records, log)

    def test_invalid_protocol_is_refused(self):
        records, log = replay_fixture()
        last = records[2]
        for changes, error in (
            ({"request": REQUEST + b" "}, "request bytes differ"),
            ({"request": json.dumps({**BODY, "seed": 3}, sort_keys=True).encode()}, "request bytes differ"),
            ({"after": replace(ENGINE, start_ticks=101)}, "identity or pins changed"),
            ({"before": replace(ENGINE, pid=43)}, "identity or pins changed"),
            ({"started": records[1].ended - 1}, "not serial"),
            ({"http_status": 503}, "unsuccessful"),
            ({"api_reused": 1}, "zero-reuse"),
            ({"engine_reused": None}, "zero-reuse"),
            ({"engine_read": PROMPT_TOKENS - 1}, "full-read"),
            ({"finish": ""}, "finish"),
            ({"offset_before": last.offset_before - 1}, "boundaries"),
            ({"offset_before": last.offset_before + 1}, "boundaries"),
            ({"offset_after": last.offset_before}, "boundaries"),
            ({"offset_after": len(log) + 1}, "boundaries"),
            ({"completion_tokens": 3}, "count mismatch"),
            ({"raw_sha256": "0" * 64}, "hash mismatch"),
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(FixtureError, error):
                compare_replay(REQUEST, PROMPT_TOKENS, (*records[:2], replace(last, **changes)), log)

    def test_missing_or_failed_warmup_is_refused(self):
        records, log = replay_fixture()
        with self.assertRaisesRegex(FixtureError, "one warm-up"):
            compare_replay(REQUEST, PROMPT_TOKENS, records[1:], log)
        with self.assertRaisesRegex(FixtureError, "unsuccessful request: warmup"):
            compare_replay(REQUEST, PROMPT_TOKENS, (replace(records[0], http_status=503), *records[1:]), log)

    def test_truncated_malformed_and_unassigned_log_bytes_are_refused(self):
        records, log = replay_fixture()
        broken = log[:-1]
        with self.assertRaisesRegex(FixtureError, "truncated"):
            compare_replay(REQUEST, PROMPT_TOKENS, (*records[:2], replace(records[2], offset_after=len(broken))), broken)
        with self.assertRaisesRegex(FixtureError, "malformed"):
            compare_replay(REQUEST, PROMPT_TOKENS, records, log.replace(b"T 23", b"X 23"))
        with self.assertRaisesRegex(FixtureError, "unassigned"):
            compare_replay(REQUEST, PROMPT_TOKENS, records, log + b"T 100\n")

    def test_wrong_recipe_is_refused_even_if_all_three_records_agree(self):
        records, log = replay_fixture()
        for change in ({"loop_passes": 1}, {"prompt_cache": 1}, {"conversation_cache_mib": 1},
                       {"disk_cache_dir": "fixture-cache"}, {"pool_scan_resist": 1},
                       {"prefill_atomics": "allowed"}, {"wave64": True}, {"tuning": True},
                       {"simt": True}, {"adapter_sha256": "0" * 64}, {"pack": "other"}):
            with self.subTest(change=change), self.assertRaisesRegex(FixtureError, "wrong T=2"):
                other = replace(ENGINE, pins=replace(PINS, **change))
                variants = tuple(replace(rec, before=other, after=other) for rec in records)
                compare_replay(REQUEST, PROMPT_TOKENS, variants, log)

    def test_request_must_pin_seed_temp_zero_and_thinking_off(self):
        records, log = replay_fixture()
        for changes, error in (({"seed": None}, "seed"), ({"temperature": 0.1}, "temperature"),
                               ({"chat_template_kwargs": {"enable_thinking": True}}, "thinking")):
            body = json.dumps({**BODY, **changes}).encode()
            with self.subTest(changes=changes), self.assertRaisesRegex(FixtureError, error):
                compare_replay(body, PROMPT_TOKENS, records, log)
        with self.assertRaisesRegex(FixtureError, "duplicate request key"):
            compare_replay(b'{"seed":1,"seed":2}', PROMPT_TOKENS, records, log)


INVENTORY = ("policy.json", "state/park/a.sess")
BINDING = Binding("test-attempt-1", 3, 31, 17, "fixture-source", "fixture-archive", "fixture-fence", 90)
NOW = 89


def backup_fixture():
    before = {INVENTORY[0]: SourceFile(1, 3, 50, 51, b"synthetic policy"),
              INVENTORY[1]: SourceFile(1, 5, 60, 61, b"\x00synthetic cache")}
    after = dict(before)
    manifest = manifest_bytes(BINDING, INVENTORY, after)
    reopened = {**{path: file.data for path, file in after.items()}, MANIFEST: manifest}
    trace = (Sync("file", INVENTORY[0], True), Sync("file", INVENTORY[1], True),
             Sync("file", MANIFEST, True), Sync("directory", "state/park", True),
             Sync("directory", "state", True), Sync("directory", ".", True),
             Sync("directory", "..", True))
    receipt = Receipt(BINDING, INVENTORY, sha256(manifest).hexdigest())
    return BackupEvidence(before, after, reopened, trace, receipt)


class BackupTests(unittest.TestCase):
    def setUp(self):
        self.evidence = backup_fixture()

    def validate(self, **changes):
        return validate_backup(BINDING, INVENTORY, replace(self.evidence, **changes), NOW)

    def test_complete_reopened_archive_and_bound_receipt(self):
        self.assertEqual(self.validate(), self.evidence.receipt)
        manifest = json.loads(self.evidence.reopened_archive[MANIFEST])
        self.assertEqual(tuple(row["path"] for row in manifest["files"]), INVENTORY)
        self.assertEqual(manifest["files"][1]["sha256"], sha256(b"\x00synthetic cache").hexdigest())

    def test_missing_extra_and_changing_source_files(self):
        original = self.evidence.source_before[INVENTORY[0]]
        for after, error in (
            ({INVENTORY[0]: original}, "agreed inventory"),
            ({**self.evidence.source_after, "unexpected": original}, "agreed inventory"),
            ({**self.evidence.source_after, INVENTORY[0]: replace(original, inode=100)}, "identity changed"),
            ({**self.evidence.source_after, INVENTORY[0]: replace(original, ctime_ns=100)}, "identity changed"),
            ({**self.evidence.source_after, INVENTORY[0]: replace(original, data=b"new")}, "bytes or identity changed"),
        ):
            with self.subTest(after=after), self.assertRaisesRegex(FixtureError, error):
                self.validate(source_after=after)
        with self.assertRaisesRegex(FixtureError, "agreed inventory"):
            self.validate(source_before={})

    def test_archive_missing_or_tampered(self):
        reopened = self.evidence.reopened_archive
        for archive, error in (
            ({k: v for k, v in reopened.items() if k != INVENTORY[1]}, "archive inventory differs"),
            ({**reopened, INVENTORY[1]: b"tampered"}, "backup bytes changed"),
            ({**reopened, MANIFEST: b"tampered"}, "manifest changed"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(FixtureError, error):
                self.validate(reopened_archive=archive)

    def test_bad_sync_aborts(self):
        trace = self.evidence.sync_trace
        for bad in ((*trace[:-1], replace(trace[-1], ok=False)),
                    (replace(trace[0], ok=False), *trace[1:]),
                    trace[:-1], tuple(reversed(trace))):
            with self.subTest(bad=bad), self.assertRaisesRegex(FixtureError, "sync failed"):
                self.validate(sync_trace=bad)

    def test_receipt_is_bound_to_current_attempt_and_manifest(self):
        receipt = self.evidence.receipt
        for wrong in ({"challenge": "old"}, {"generation": 2}, {"supervisor_pid": 88},
                      {"supervisor_start_ticks": 16}, {"source_id": "other"},
                      {"destination_id": "other"}, {"writer_fence_id": "released"}):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(FixtureError, "receipt bound"):
                self.validate(receipt=replace(receipt, binding=replace(BINDING, **wrong)))
        with self.assertRaisesRegex(FixtureError, "receipt bound"):
            self.validate(receipt=replace(receipt, inventory=INVENTORY[:1]))
        with self.assertRaisesRegex(FixtureError, "manifest hash differs"):
            self.validate(receipt=replace(receipt, manifest_sha256="0" * 64))
        with self.assertRaisesRegex(FixtureError, "stale receipt"):
            validate_backup(BINDING, INVENTORY, self.evidence, BINDING.expires_at)

    def test_unsafe_or_ambiguous_inventory_refused(self):
        for inventory in ((), ("../outside",), ("/absolute",), (MANIFEST,), ("a", "a"), ("a", "a/b")):
            with self.subTest(inventory=inventory), self.assertRaises(FixtureError):
                validate_backup(BINDING, inventory, self.evidence, NOW)

    def test_failed_gate_cannot_reach_simulated_stop(self):
        route = simulate_restore_route(BINDING, INVENTORY, replace(self.evidence, sync_trace=()), NOW)
        self.assertEqual(route[0], "pre-stop")
        self.assertTrue(route[1].startswith("failed:sync failed"))
        self.assertEqual(len(route), 2)

    def test_restore_on_partial_stop_post_stop_failure_and_success(self):
        for failure, events in (
            ("stop", ("pre-stop", "stop", "failed:stop", "restore")),
            ("replay", ("pre-stop", "stop", "replay", "failed:replay", "restore")),
            (None, ("pre-stop", "stop", "replay", "restore")),
        ):
            with self.subTest(failure=failure):
                self.assertEqual(simulate_restore_route(BINDING, INVENTORY, self.evidence, NOW, failure), events)


if __name__ == "__main__":
    unittest.main()
