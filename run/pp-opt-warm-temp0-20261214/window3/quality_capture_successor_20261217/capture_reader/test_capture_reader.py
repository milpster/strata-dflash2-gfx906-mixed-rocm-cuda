"""Exercise the offline reader with sealed files and independently built plans."""
import base64
import copy
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

import capture_reader as reader


SCHEMA = "strata.score_window_tap.v1"
PIN = "c034259e7f910839a37f2d235c437fb6e6aa2f8f2ea23579533871b45d433546"
DEVICE = (2, 5)
ENGINE = dict(pid=501, start_ticks=15000, exe_sha256="e" * 64)
HELPER = dict(pid=502, start_ticks=15001, exe_sha256="f" * 64)
CHANNEL = "window_channel"
ARMS = ("loop_off", "loop_on")
PATHS = {"tsv": "records/scores.tsv", "receipts": "records/score_windows.jsonl",
         "transcript": "records/request_transcript.json"}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def js(obj):
    return json.dumps(obj, separators=(",", ":")).encode() + b"\n"


def b64(raw):
    return base64.b64encode(raw).decode("ascii")


def visit(stage, bounds, hop, num, runs):
    return {"stage": stage, "tuple": [DEVICE[stage], *bounds, hop, num],
            "runs": [{"lb": lb, "le": le, "pass": p} for lb, le, p in runs]}


OFF = [visit(0, (0, 30), -1, -1, [(0, 30, 0)]), visit(1, (30, 48), -1, -1, [(30, 48, 0)])]
ON = [visit(0, (0, 30), 0, 0, [(0, 30, 0)]), visit(1, (30, 48), 1, 0, [(30, 32, 0)]),
      visit(0, (0, 30), 2, 1, [(16, 30, 1)]), visit(1, (30, 48), 3, 1, [(30, 32, 1), (32, 48, 0)])]
TOT = dict(attempts=0, accepted_rows=0, accepted_replies=0, zero_claims=0, busy_q8k=0, busy_q8_1=0,
           timeouts=0, protocol_failures=0, validation_failures=0, fallbacks=0)


class Fixture:
    def __init__(self):
        self.segments = json.loads((reader.ROOT / "data/quant_quality/v1/set.ids.json").read_bytes())["segments"]
        self.witness_calls = 0
        self.plans = {}
        self.seq = self.commit_id = 0
        self.raw_tsv = bytearray()
        self.receipts = []
        self.plan_def = {}
        self.plan_requests = []
        ordinal = 0
        for passes, arm, visits in zip((1, 2), ARMS, (OFF, ON)):
            requests = []
            segments = [("warmup", {"name": "warm", "ids": [44, 45]})] + [("scored", s) for s in self.segments]
            for kind, seg in segments:
                ordinal += 1
                ids = seg["ids"]
                gen = (f"GEN 1 loop_passes={passes} " + ",".join(map(str, ids)) + "\n").encode()
                req = dict(request_ordinal=ordinal, kind=kind, segment=seg["name"], gen_b64=b64(gen),
                           score_positions=len(ids) - 1 if kind == "scored" else 0,
                           visits=copy.deepcopy(visits) if kind == "scored" else [])
                requests.append(req)
                self.plan_requests.append((arm, req, gen, ids))
            self.plan_def[arm] = dict(schema=SCHEMA, schema_sha256=PIN, arm=arm, requests=requests)
        self.repin()
        self.header = dict(schema=SCHEMA, schema_sha256=PIN, run_id="mock_pair", manifest_sha256=sha(self.manifest))
        self.transcript = dict(header=self.header, engine=ENGINE, helper=HELPER, channel=CHANNEL,
                               arms=[dict(arm=a, plan_sha256=self.plan_hashes[a]) for a in ARMS],
                               warmups=[], scored=[], captures=[], writer=None, engine_final=None)
        self.capture_ids = {}
        for arm, specs in zip(ARMS, (OFF, ON)):
            for width in (1, 998):
                for i, spec in enumerate(specs):
                    cap_id = len(self.capture_ids) + 1
                    self.capture_ids[arm, width, i] = cap_id
                    cap = dict(**copy.deepcopy(spec), generation=cap_id, create_seq=self.tick(), retire_seq=None,
                               bank=dict(head=0, ar_off=0, sel_long=0, variant="exec"), T=width)
                    self.transcript["captures"].append(cap)
        for arm, req, gen, ids in self.plan_requests:
            self.record_request(arm, req, gen, ids)
        self.final = self.tick()
        self.transcript["captures"][0]["retire_seq"] = self.final
        self.final = self.tick()

    def tick(self):
        self.seq += 1
        return self.seq

    def repin(self):
        self.plans = {a: js(p) for a, p in self.plan_def.items()}
        self.plan_hashes = {a: sha(p) for a, p in self.plans.items()}
        self.manifest = js(dict(arm_plan_sha256=self.plan_hashes))

    def verify(self, run_id, manifest):
        self.witness_calls += 1
        if run_id != "mock_pair" or manifest != self.manifest:
            raise ValueError("not fixture's independently reviewed manifest")
        return ENGINE, HELPER, CHANNEL, DEVICE

    def prepare(self, **changes):
        return reader.preflight(**(dict(run_id="mock_pair", manifest_bytes=self.manifest,
            manifest_sha256=sha(self.manifest), plan_bytes=self.plans, verify_supervisor=self.verify) | changes))

    def record_request(self, arm, req, gen, ids):
        ordinal, segment = req["request_ordinal"], req["segment"]
        scored = req["kind"] == "scored"
        commits, windows = [], []
        q = 0
        for index, width in enumerate((1, 998) if scored else (1,)):
            visits, attempts = [], []
            totals = dict(TOT)
            for i, spec in enumerate(req["visits"]):
                submit = self.tick()
                if i == 0:
                    a = dict(attempt=0, helper=HELPER, channel=CHANNEL, visit=i, layer=0, row_group=0,
                             **{"pass": 0}, branch="pre_begin", outcome="zero_claim", candidate_count=0,
                             begin=None, finish=None, publication=None)
                    totals.update(attempts=1, zero_claims=1)
                    if index == 1:
                        token = self.tick()
                        a.update(branch="q8k", outcome="accepted", candidate_count=2,
                                 begin=dict(token=token, seq=token, claim_rows=[1, 0]),
                                 finish=dict(token=token, seq=self.tick(), validated_rows=[1, 0]),
                                 publication=dict(seq=self.tick(), visit=i, row_group=0, rows=[1, 0]))
                        totals.update(accepted_replies=1, accepted_rows=2, zero_claims=0)
                    attempts.append(a)
                visits.append(dict(**copy.deepcopy(spec), bank=dict(head=0, ar_off=0, sel_long=0, variant="exec"),
                                   q=q, T=width, generation=self.capture_ids[arm, width, i], submit_seq=submit,
                                   complete_seq=self.tick()))
            start = len(self.raw_tsv)
            lines = []
            for p in range(q, q + width):
                target = ids[p + 1]
                columns = [str(p), str(target), "-1.0", "0", "-0.2", str(int(target == 0)), "-3.0", "nan"]
                lines.append("\t".join(columns + [f"{i}:-1.0" for i in range(64)]) + "\n")
            raw = "".join(lines).encode()
            self.raw_tsv.extend(raw)
            for stage in (0, 1):
                self.commit_id += 1
                commits.append(dict(id=self.commit_id, stage=stage, window=index, submit_seq=self.tick(),
                                    complete_seq=self.tick()))
            score = dict(q=q, T=width, rows=width, span=dict(start=start, end=len(self.raw_tsv), sha256=sha(raw)),
                         work_done_seq=self.tick())
            windows.append(score)
            if scored:
                self.receipts.append(dict(header=self.header, arm=arm, plan_sha256=self.plan_hashes[arm],
                    segment=segment, request_ordinal=ordinal, gen_sha256=sha(gen), window=index, score=score,
                    visits=visits, attempts=attempts, totals=totals))
            q += width
        done = f"DONE 1 {len(ids)} 1.0 0.1 length 0 0 0 0 0 0 0 0.0 {len(ids)} 0 chunk=1 experts_streamed=0\n"
        stdout = (f"RESUME 0\nPP 1 {len(ids)} 1 1.0\nREUSED 0\nT 2\n" + done).encode()
        exchange = dict(arm=arm, segment=segment, request_ordinal=ordinal, gen_b64=b64(gen), stdout_b64=b64(stdout),
                        terminal_seq=self.tick(), commits=commits)
        self.transcript["scored" if scored else "warmups"].append(
            dict(exchange=exchange, receipt_count=len(windows)) if scored else dict(exchange=exchange, windows=windows))

    def publish(self, root, *, edit_transcript=None, edit_seal=None, receipts_raw=None):
        (root / "records").mkdir(exist_ok=True)
        files = {}
        for key, raw in (("tsv", bytes(self.raw_tsv)), ("receipts", receipts_raw if receipts_raw is not None else
                                                       b"".join(map(js, self.receipts)))):
            path = root / PATHS[key]
            path.write_bytes(raw)
            st = path.stat()
            files[key] = dict(path=PATHS[key], file=dict(dev=st.st_dev, ino=st.st_ino), bytes=len(raw), sha256=sha(raw))
        self.transcript["writer"] = dict(engine=ENGINE, tsv=dict(file=files["tsv"]["file"], fd=11),
                                         receipts=dict(file=files["receipts"]["file"], fd=12))
        self.transcript["engine_final"] = dict(seq=self.final, **{k: {f: files[k][f] for f in ("file", "bytes")}
                                                                     for k in ("tsv", "receipts")})
        if edit_transcript:
            edit_transcript(self.transcript)
        raw = js(self.transcript)
        path = root / PATHS["transcript"]
        path.write_bytes(raw)
        st = path.stat()
        files["transcript"] = dict(path=PATHS["transcript"], file=dict(dev=st.st_dev, ino=st.st_ino), bytes=len(raw),
                                   sha256=sha(raw))
        seal = dict(header=self.header, engine=ENGINE, helper=HELPER, files=files)
        if edit_seal:
            edit_seal(seal)
        raw = js(seal)
        (root / "records/quality_evidence_seal.json").write_bytes(raw)
        return raw


class ReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.template = Fixture()

    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="reader_test_", dir=Path(__file__).resolve().parent)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = copy.deepcopy(self.template)
        self.ready = self.data.prepare()

    def refusal(self, code, seal):
        with self.assertRaises(reader.Rejected) as caught:
            reader.admit(self.root, self.ready, trusted_seal_bytes=seal)
        self.assertEqual(code, caught.exception.code, str(caught.exception))

    def test_both_split_30_arms_zero_claim_window_and_warmups_pass(self):
        evidence, warmup_rows = reader.admit(self.root, self.ready,
                                             trusted_seal_bytes=self.data.publish(self.root))
        self.assertEqual(warmup_rows, 2)
        for arm in ARMS:
            self.assertEqual(list(evidence[arm]), [s["name"] for s in self.data.segments])
            self.assertEqual(sum(r.count(b"\n") for r in evidence[arm].values()), 4995)
            self.assertTrue(all(r.count(b"\n") == 999 for r in evidence[arm].values()))

    def test_legacy_only_input(self):
        self.refusal("LEGACY_QUALITY_INPUT", b"SCORE_WINDOW 1 2 0 1\n")
        self.refusal("LEGACY_QUALITY_INPUT", js({"score_join": {}}))

    def test_correct_tuple_but_reordered_last_visit_runs(self):
        cyc = next(r for r in self.data.receipts if r["arm"] == "loop_on")
        cyc["visits"][-1]["runs"].reverse()
        self.refusal("VISIT_RUNS", self.data.publish(self.root))

    def test_busy_mislabeled_zero_claim(self):
        self.data.receipts[0]["attempts"][0].update(branch="q8k", candidate_count=4)
        self.refusal("HELPER_BRANCH_WITNESS", self.data.publish(self.root))

    def test_truthful_busy_refuses_distinctly(self):
        rec = self.data.receipts[0]
        rec["attempts"][0].update(branch="q8_1", outcome="busy_q8_1", candidate_count=3)
        rec["totals"].update(zero_claims=0, busy_q8_1=1)
        self.refusal("HELPER_BUSY_Q8_1", self.data.publish(self.root))

    def test_timeout_is_not_busy_or_zero_claim(self):
        rec = self.data.receipts[0]
        rec["attempts"][0].update(branch="q8k", outcome="timeout", candidate_count=3)
        rec["totals"].update(zero_claims=0, timeouts=1)
        self.refusal("HELPER_TIMEOUT", self.data.publish(self.root))

    def test_segment_without_credited_rows(self):
        rec = self.data.receipts[1]
        rec["attempts"] = copy.deepcopy(self.data.receipts[0]["attempts"])
        rec["totals"] = dict(self.data.receipts[0]["totals"])
        self.refusal("NO_CREDITED_HELPER_ROWS", self.data.publish(self.root))

    def test_post_flush_commit_failure_refuses_surviving_prefix(self):
        def fail(transcript):
            ex = transcript["scored"][-1]["exchange"]
            ex["commits"][-1]["complete_seq"] = ex["terminal_seq"]
        seal = self.data.publish(self.root, edit_transcript=fail)
        raw = (self.root / PATHS["tsv"]).read_bytes()
        self.refusal("COMMIT_COMPLETION", seal)
        self.assertEqual(raw, (self.root / PATHS["tsv"]).read_bytes())

    def test_scored_prelaunch_overlaps_previous_request(self):
        self.data.receipts[0]["visits"][0]["submit_seq"] = self.data.transcript["warmups"][0]["exchange"]["terminal_seq"] - 1
        self.refusal("SCORED_PRELAUNCH_OR_OVERLAP", self.data.publish(self.root))

    def test_stale_capture_generation(self):
        self.data.transcript["captures"][0]["retire_seq"] = self.data.receipts[0]["visits"][0]["submit_seq"]
        self.refusal("CAPTURE_GENERATION", self.data.publish(self.root))

    def test_mutated_span_even_with_consistent_outer_seal(self):
        self.data.receipts[-1]["score"]["span"]["sha256"] = "0" * 64
        self.refusal("SPAN_HASH", self.data.publish(self.root))

    def test_gap_in_span(self):
        self.data.receipts[-1]["score"]["span"]["start"] += 1
        self.refusal("SPAN_ACCOUNTING", self.data.publish(self.root))

    def test_missing_seal(self):
        self.refusal("MISSING_SEAL", None)
        seal = self.data.publish(self.root)
        (self.root / "records/quality_evidence_seal.json").unlink()
        self.refusal("MISSING_OR_UNSAFE_SEAL", seal)

    def test_mismatched_seal(self):
        seal = self.data.publish(self.root)
        (self.root / "records/quality_evidence_seal.json").write_bytes(seal + b"\n")
        self.refusal("SEAL_MISMATCH", seal)

    def test_mismatched_member_digest(self):
        seal = self.data.publish(self.root)
        tsv = self.root / PATHS["tsv"]
        raw = tsv.read_bytes()
        tsv.write_bytes(b"9" + raw[1:])
        self.refusal("SEALED_HASH", seal)

    def test_short_write_even_with_consistent_outer_seal(self):
        self.data.raw_tsv.pop()
        self.refusal("SPAN_ACCOUNTING", self.data.publish(self.root))

    def test_wrong_frozen_target_with_correct_hashes(self):
        span = self.data.receipts[0]["score"]["span"]
        raw = self.data.raw_tsv[span["start"]:span["end"]]
        target_offset = raw.index(b"\t") + 1
        orig = raw[target_offset]
        raw[target_offset] = ord("2") if orig == ord("1") else ord("1")
        self.data.raw_tsv[span["start"]:span["end"]] = raw
        span["sha256"] = sha(raw)
        self.refusal("FROZEN_ROW_KEYS", self.data.publish(self.root))

    def test_unknown_or_downgraded_schema(self):
        for schema in ("strata.score_window_tap.v0", "strata.score_window_tap.v2"):
            with self.subTest(schema=schema):
                self.refusal("SCHEMA_VERSION", self.data.publish(self.root, edit_seal=lambda s: s["header"].update(schema=schema)))

    def test_partial_receipt(self):
        self.refusal("RECEIPT_FRAMING", self.data.publish(self.root, receipts_raw=b"".join(map(js, self.data.receipts))[:-1]))

    def test_wrong_schema_digest(self):
        self.refusal("SCHEMA_PIN", self.data.publish(self.root,
                     edit_seal=lambda s: s["header"].update(schema_sha256="0" * 64)))

    def test_duplicate_key_and_noncanonical_integers(self):
        rest = b"".join(map(js, self.data.receipts[1:]))
        first = js(self.data.receipts[0])
        for replace, code in ((b'"q":0,"q":0', "DUPLICATE_KEY"), (b'"q":-0', "WIRE_INTEGER"),
                              (b'"q":0e0', "WIRE_INTEGER"), (b'"q":true', "WIRE_TYPE"),
                              (b'"q":18446744073709551616', "WIRE_INTEGER")):
            with self.subTest(replace=replace):
                self.refusal(code, self.data.publish(self.root,
                             receipts_raw=first.replace(b'"q":0', replace, 1) + rest))

    def test_missing_stage_commit(self):
        self.data.transcript["scored"][-1]["exchange"]["commits"].pop()
        self.refusal("MISSING_WINDOW_COMMIT", self.data.publish(self.root))

    def test_checked_wait_may_cover_more_than_one_commit_on_the_same_stage(self):
        ex = self.data.transcript["scored"][-1]["exchange"]
        first = ex["commits"][-1]
        score = self.data.receipts[-1]["score"]
        first["complete_seq"] = score["work_done_seq"]
        ex["commits"].append(dict(id=first["id"] + 1, stage=first["stage"], window=None,
                                  submit_seq=first["complete_seq"] - 1, complete_seq=first["complete_seq"]))
        ex["terminal_seq"] += 1
        score["work_done_seq"] += 1
        self.data.transcript["captures"][0]["retire_seq"] += 1
        self.data.final += 1
        evidence, _ = reader.admit(self.root, self.ready, trusted_seal_bytes=self.data.publish(self.root))
        self.assertEqual(len(evidence["loop_on"]), 5)

    def test_unpublished_helper_rows(self):
        self.data.receipts[1]["attempts"][0]["publication"] = None
        self.refusal("HELPER_DELIVERY", self.data.publish(self.root))

    def test_reused_token(self):
        first = self.data.receipts[1]["attempts"][0]["begin"]["token"]
        self.data.receipts[-1]["attempts"][0]["begin"]["token"] = first
        self.data.receipts[-1]["attempts"][0]["finish"]["token"] = first
        self.refusal("HELPER_TOKEN", self.data.publish(self.root))

    def test_failed_done(self):
        ex = self.data.transcript["scored"][-1]["exchange"]
        ex["stdout_b64"] = b64(base64.b64decode(ex["stdout_b64"]).replace(b"length", b"cancel"))
        self.refusal("INVALID_DONE", self.data.publish(self.root))

    def test_writer_descriptors_are_not_exclusive(self):
        def alias(transcript):
            transcript["writer"]["receipts"]["fd"] = transcript["writer"]["tsv"]["fd"]
        self.refusal("EXCLUSIVE_WRITER", self.data.publish(self.root, edit_transcript=alias))

    def test_matching_content_replacement_is_not_original(self):
        seal = self.data.publish(self.root)
        original = self.root / PATHS["tsv"]
        replacement = original.with_name("replacement.tsv")
        replacement.write_bytes(original.read_bytes())
        os.replace(replacement, original)
        self.refusal("FILE_IDENTITY", seal)

    def test_wrong_manifest_pin_never_calls_supervisor(self):
        with self.assertRaises(reader.Rejected) as caught:
            self.data.prepare(manifest_sha256="0" * 64)
        self.assertEqual(caught.exception.code, "MANIFEST_PIN")
        self.assertEqual(self.data.witness_calls, 1)

    def test_tap_plan_fingerprint_cannot_replace_independent_pin(self):
        plans = dict(self.data.plans)
        plans["loop_on"] = plans["loop_on"].replace(b'"score_positions":999', b'"score_positions":998', 1)
        with self.assertRaises(reader.Rejected) as caught:
            self.data.prepare(plan_bytes=plans)
        self.assertEqual(caught.exception.code, "PLAN_PIN")
        self.assertEqual(self.data.witness_calls, 1)

    def test_missing_plan_refuses(self):
        with self.assertRaises(reader.Rejected) as caught:
            self.data.prepare(plan_bytes={"loop_off": self.data.plans["loop_off"]})
        self.assertEqual(caught.exception.code, "PLAN_INPUTS")


if __name__ == "__main__":
    unittest.main()
