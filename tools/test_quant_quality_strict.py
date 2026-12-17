"""Offline tests for the opt-in strict coverage check: tools/quant_quality.py compare --strict-coverage and the strict
mode of tools/quant_quality_gate_check.py.  No GPU, no engine, no capture: synthetic TSV files only.

    python -m unittest tools.test_quant_quality_strict

The strict path proves that each arm carries exactly the frozen ids file's (q, ids[q+1]) keys, one row per key, in the
frozen segment order, with claimed ordered non-overlapping slices - and it keeps the legacy compare and the legacy
gate output byte-identical.  Offline strict coverage is never a helper-on clearance: the integrated verdict stays
fail-closed unavailable unless matched pins, helper usage and effective pass evidence are in the document.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))
import quant_quality as QQ  # noqa: E402
import quant_quality_gate_check as GC  # noqa: E402

SCRATCH_ROOT = ROOT / "run" / "qq-strict-20261217"
TOP = 64
TOP_IDS = list(range(100, 100 + TOP))


def ids_doc(segs=None, **kw):
    segs = segs or [("alpha", [10, 11, 12, 13, 14, 15]), ("beta", [20, 21, 22, 23, 24])]
    doc = {"version": "vtest", "seg_tokens": 6,
           "segments": [{"name": n, "ids": list(i)} for n, i in segs]}
    doc.update(kw)
    return doc


def num(value):
    return value if isinstance(value, str) else "%.9f" % value


def row(q, target, logp=-1.0, argmax=100, imend=-3.0, noimend=-1.0, top_ids=None, lp=None):
    top_ids = top_ids or TOP_IDS
    pairs = "\t".join("%d:%.6f" % (t, -0.5 - 0.01 * i) for i, t in enumerate(top_ids))
    flag = 1 if target == argmax else 0
    if lp is None:
        lp = num(logp)
    return "\t".join([str(q), str(target), lp, str(argmax), "-0.500000000", str(flag),
                       num(imend), num(noimend), pairs])


def build_run(directory, ids, name="arm.tsv", logp=-1.0, skip=(), overrides=None, slices=None, rows_extra=(),
              drop_last=None, order=None):
    """A strict-shaped RUN.tsv (plus .seg.json) for the given ids document.  skip: (segment, q) pairs to omit."""
    overrides = overrides or {}
    lines, segs = [], []
    for seg in ids["segments"]:
        first = len(lines)
        for q in range(len(seg["ids"]) - 1):
            if (seg["name"], q) in skip:
                continue
            target = seg["ids"][q + 1]
            line = overrides.get((seg["name"], q), row(q, target, logp=logp))
            lines.append(line)
        segs.append({"name": seg["name"], "first_line": first, "end_line": len(lines)})
    if drop_last is not None:
        lines = lines[:drop_last]
        for s in segs:
            s["end_line"] = min(s["end_line"], drop_last)
    lines.extend(rows_extra)
    if order:
        segs = [segs[i] for i in order]
    path = Path(directory) / name
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    meta = {"segments": slices if slices is not None else segs, "config": "synthetic", "args": [], "env": []}
    Path(str(path) + ".seg.json").write_text(json.dumps(meta), encoding="utf-8")
    return path


def write_ids(directory, doc, name="set.ids.json"):
    path = Path(directory) / name
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def out(result):
    """A refusal from argparse/SystemExit goes to stderr; the strict table goes to stdout.  The tests read both."""
    return result.stdout + result.stderr


def run_cli(*argv, stdin=None):
    return subprocess.run([sys.executable, *[str(a) for a in argv]], cwd=str(ROOT), input=stdin,
                          capture_output=True, text=True)


def strict_doc(values, strict=None, integrated=None):
    """A strict document with synthetic unrounded values, for the gate check's bar arithmetic."""
    doc = {
        "strict_coverage": strict if strict is not None else {
            "enabled": True,
            "ids": {"path": "set.ids.json", "sha256": "a" * 64, "version": "vtest", "seg_tokens": 6,
                    "vocab_size": None},
            "segments": [{"name": "alpha", "ids": 6, "expected_keys": 5},
                         {"name": "beta", "ids": 5, "expected_keys": 4}],
            "arms": [{"role": "reference", "path": "/x/ref.tsv", "sha256": "b" * 64,
                      "seg_json_sha256": "c" * 64, "rows": 9, "keys": "exact", "segments": ["alpha", "beta"]},
                     {"role": "run", "path": "/x/run.tsv", "sha256": "d" * 64,
                      "seg_json_sha256": "e" * 64, "rows": 9, "keys": "exact", "segments": ["alpha", "beta"]}],
        },
        "values": {"all": {"positions": 9, "top1": 1.0, "kl": 0.0, "kl_p99": 0.0, "ppl": 100.0,
                           "ppl_ref": 100.0}},
        "integrated": integrated if integrated is not None else {"state": "unavailable", "missing": ["pins"]},
    }
    doc["values"]["all"].update(values)
    return doc


def integrated_available():
    pin = "f" * 64
    return {"state": "available",
            "pins": {"engine": {"reference": pin, "run": pin}, "helper": {"reference": pin, "run": pin},
                     "matched": True},
            "legs": [{"name": "warmup", "helper": True, "effective_pass": True},
                     {"name": "warm_repeat_1", "helper": True, "effective_pass": True}]}


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=str(SCRATCH_ROOT)))
        self.ids = ids_doc()
        self.ids_path = write_ids(self.tmp, self.ids)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def strict(self, ref, run, *extra, expect=0):
        out = self.tmp / "doc.json"
        r = run_cli(TOOLS / "quant_quality.py", "compare", ref, run, "--strict-coverage", "--ids", self.ids_path,
                    "--json", out, *extra)
        self.assertEqual(r.returncode, expect, r.stdout + r.stderr)
        doc = json.loads(out.read_text()) if out.exists() else None
        return r, doc

    def gate(self, doc, *extra, expect=1):
        path = self.tmp / ("gate%d.json" % len(list(self.tmp.glob("gate*.json"))))
        path.write_text(json.dumps(doc), encoding="utf-8")
        r = run_cli(TOOLS / "quant_quality_gate_check.py", "--strict-json", path, *extra)
        self.assertEqual(r.returncode, expect, r.stdout + r.stderr)
        return r


class Positive(Base):
    def test_exact_keys_both_arms_pass_and_bound_the_bytes(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv")
        r, doc = self.strict(ref, run)
        self.assertIn("keys exact", out(r))
        sc = doc["strict_coverage"]
        self.assertIs(sc["enabled"], True)
        self.assertEqual([a["role"] for a in sc["arms"]], ["reference", "run"])
        self.assertEqual([s["name"] for s in sc["segments"]], ["alpha", "beta"])
        self.assertEqual(sc["arms"][0]["sha256"], QQ.sha256_bytes(ref.read_bytes()))
        self.assertEqual(sc["arms"][1]["seg_json_sha256"], QQ.sha256_bytes(Path(str(run) + ".seg.json").read_bytes()))
        self.assertEqual(sc["ids"]["sha256"], QQ.sha256_bytes(self.ids_path.read_bytes()))
        self.assertAlmostEqual(doc["values"]["all"]["top1"], 1.0)
        self.assertAlmostEqual(doc["values"]["all"]["kl"], 0.0)
        self.assertEqual(doc["values"]["all"]["positions"], 9)

    def test_provenance_is_labelled_bound_declared_and_not_bound(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv")
        cap = self.tmp / "capture.json"
        cap.write_text(json.dumps({"engine": "pin"}), encoding="utf-8")
        r, doc = self.strict(ref, run, "--declared-capture", cap)
        prov = doc["strict_coverage"]["provenance"]
        self.assertIs(prov["capture_bound"], False)
        self.assertEqual(prov["clearance"], "none")
        self.assertEqual(prov["declared"][0]["sha256"], QQ.sha256_bytes(cap.read_bytes()))
        self.assertIs(prov["declared"][0]["proven"], False)
        self.assertTrue(any("pins" in x for x in prov["not_bound"]))
        self.assertIn("not a clearance", out(r))

    def test_expected_digests_are_enforced_when_supplied(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv")
        ids_sha = QQ.sha256_bytes(self.ids_path.read_bytes())
        self.strict(ref, run, "--expect-ids-sha256", ids_sha,
                    "--expect-sha256", ids_sha and QQ.sha256_bytes(ref.read_bytes()),
                    "--expect-sha256", QQ.sha256_bytes(run.read_bytes()))

    def test_values_track_the_arms_so_the_comparison_is_real(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv", logp=-1.0)
        worse = -(1.0 + math.log(1.005))
        run = build_run(self.tmp, self.ids, name="run.tsv", logp=worse)
        r, doc = self.strict(ref, run)
        v = doc["values"]["all"]
        self.assertAlmostEqual((v["ppl"] - v["ppl_ref"]) / v["ppl_ref"] * 100.0, 0.5, places=5)


class NegativeKeys(Base):
    def test_a_missing_row_is_refused(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv", skip={("alpha", 2)})
        r, _ = self.strict(ref, run, expect=1)
        self.assertIn("expected 5", out(r))
        self.assertIn("missing 1", out(r))

    def test_an_extra_row_is_refused(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv")
        lines = run.read_text().splitlines()
        lines.append(row(4, 24))                      # beta has keys q = 0..3; this is a fifth, unclaimed key
        run.write_text("\n".join(lines) + "\n")
        meta = json.loads(Path(str(run) + ".seg.json").read_text())
        meta["segments"][-1]["end_line"] = len(lines)
        Path(str(run) + ".seg.json").write_text(json.dumps(meta))
        r, _ = self.strict(ref, run, expect=1)
        self.assertIn("extra 1", out(r))

    def test_a_duplicate_position_is_refused(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv", skip={("alpha", 2)})
        lines = run.read_text().splitlines()
        lines.insert(0, lines[0])
        run.write_text("\n".join(lines) + "\n")
        meta = json.loads(Path(str(run) + ".seg.json").read_text())
        meta["segments"][0]["end_line"] += 1
        meta["segments"][1]["first_line"] += 1
        meta["segments"][1]["end_line"] += 1
        Path(str(run) + ".seg.json").write_text(json.dumps(meta))
        r, _ = self.strict(ref, run, expect=1)
        self.assertIn("appears more than once", out(r))

    def test_shifted_targets_with_the_same_count_are_refused(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv")
        lines = run.read_text().splitlines()
        pos = 0
        ids = [i for s in self.ids["segments"] for i in s["ids"]]
        # alpha q=0..4 targets ids[1..5], beta q=0..3 targets ids[7..10]; shift every target back one token
        shifted = [ids[0], ids[1], ids[2], ids[3], ids[4], ids[6], ids[7], ids[8], ids[9]]
        rebuilt = [row(q, shifted[q], logp=-1.0) for q in range(len(shifted))]
        run.write_text("\n".join(rebuilt) + "\n")
        r, _ = self.strict(ref, run, expect=1)
        self.assertIn("equal-count wrong keys", out(r))
        self.assertIn("shifted by one position", out(r))

    def test_one_wrong_target_of_the_right_count_is_refused(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv",
                        overrides={("beta", 2): row(2, 999)})
        r, _ = self.strict(ref, run, expect=1)
        self.assertIn("first difference at q 2: expected target 23, got 999", out(r))

    def test_the_same_omissions_in_both_arms_are_refused_as_an_identical_reduction(self):
        skip = {("alpha", 4)}
        ref = build_run(self.tmp, self.ids, name="ref.tsv", skip=skip)
        run = build_run(self.tmp, self.ids, name="run.tsv", skip=skip)
        r, _ = self.strict(ref, run, expect=1)
        self.assertIn("identical reduced key set", out(r))
        self.assertIn("8 rows, the ids file needs 9", out(r))

    def test_bad_row_shape_is_refused(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv",
                        overrides={("alpha", 1): "\t".join(["1", "11", "-1.0", "100"])})
        r, _ = self.strict(ref, run, expect=1)
        self.assertIn("4 tab-separated fields, expected 72", out(r))

    def test_bad_numeric_data_is_refused(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv",
                        overrides={("alpha", 1): row(1, 11, lp="abc")})
        r, _ = self.strict(ref, run, expect=1)
        self.assertIn("not a plain finite number", out(r))
        run2 = build_run(self.tmp, self.ids, name="run2.tsv", overrides={("alpha", 1): row(1, 11, lp="inf")})
        r2, _ = self.strict(ref, run2, expect=1)
        self.assertIn("not a plain finite number", out(r2))

    def test_nan_only_in_the_target_without_imend_field_is_accepted(self):
        # The engine prints nan there when the target has no <|im_end|>-stripped form (10 rows per real arm); the field
        # feeds no number in the comparison.  inf or nan anywhere else still refuses.
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv",
                        overrides={("alpha", 1): row(1, 12, noimend="nan")})
        r, _ = self.strict(ref, run)
        self.assertIn("keys exact", out(r))
        bad = build_run(self.tmp, self.ids, name="bad.tsv", overrides={("alpha", 1): row(1, 12, imend="nan")})
        r2, _ = self.strict(ref, bad, expect=1)
        self.assertIn("logp(<|im_end|>)", out(r2))

    def test_an_argmax_absent_from_the_top_list_or_a_repeated_token_is_refused(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        not_in = build_run(self.tmp, self.ids, name="notin.tsv",
                           overrides={("alpha", 1): row(1, 11, argmax=900)})
        r, _ = self.strict(ref, not_in, expect=1)
        self.assertIn("argmax 900 is not in the top-64 list", out(r))
        repeated = TOP_IDS[:-1] + [TOP_IDS[0]]
        dup = build_run(self.tmp, self.ids, name="dup.tsv",
                        overrides={("alpha", 1): row(1, 11, top_ids=repeated)})
        r2, _ = self.strict(ref, dup, expect=1)
        self.assertIn("appears twice in the top-64 list", out(r2))

    def test_an_inconsistent_flag_is_refused(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        line = row(1, 11).split("\t")
        line[5] = "1"
        run = build_run(self.tmp, self.ids, name="run.tsv", overrides={("alpha", 1): "\t".join(line)})
        r, _ = self.strict(ref, run, expect=1)
        self.assertIn("the argmax==target flag is 1 but target 11 and argmax 100 say 0", out(r))

    def test_the_same_file_twice_is_refused(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        r, _ = self.strict(ref, ref, expect=1)
        self.assertIn("same file", out(r))

    def test_a_hard_link_to_the_same_bytes_is_refused(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        link = self.tmp / "link.tsv"
        link.hardlink_to(ref)
        shutil.copy(str(ref) + ".seg.json", str(link) + ".seg.json")
        r, _ = self.strict(ref, link, expect=1)
        self.assertIn("same file", out(r))

    def test_a_wrong_expected_digest_is_refused(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv")
        r, _ = self.strict(ref, run, "--expect-ids-sha256", "0" * 64, expect=1)
        self.assertIn("the expected one is", out(r))
        r2, _ = self.strict(ref, run, "--expect-sha256", QQ.sha256_bytes(ref.read_bytes()),
                            "--expect-sha256", "0" * 64, expect=1)
        self.assertIn("expected one is", out(r2))


class NegativeSlices(Base):
    def test_overlapping_slices_are_refused(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        slices = [{"name": "alpha", "first_line": 0, "end_line": 6},
                  {"name": "beta", "first_line": 5, "end_line": 9}]
        run = build_run(self.tmp, self.ids, name="run.tsv", slices=slices)
        r, _ = self.strict(ref, run, expect=1)
        self.assertIn("overlap", out(r))

    def test_a_gap_between_slices_is_an_unclaimed_row(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        slices = [{"name": "alpha", "first_line": 0, "end_line": 4},
                  {"name": "beta", "first_line": 5, "end_line": 9}]
        run = build_run(self.tmp, self.ids, name="run.tsv", slices=slices)
        r, _ = self.strict(ref, run, expect=1)
        self.assertIn("unclaimed", out(r))

    def test_a_trailing_unclaimed_row_is_refused(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv", skip={("beta", 3)},
                        rows_extra=[row(3, 30)])
        slices = [{"name": "alpha", "first_line": 0, "end_line": 5},
                  {"name": "beta", "first_line": 5, "end_line": 8}]
        Path(str(run) + ".seg.json").write_text(json.dumps({"segments": slices}))
        r, _ = self.strict(ref, run, expect=1)
        self.assertIn("unclaimed", out(r))

    def test_a_swapped_segment_order_is_refused(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv", order=[1, 0])
        r, _ = self.strict(ref, run, expect=1)
        self.assertIn("segment order is", out(r))

    def test_a_missing_sidecar_is_refused(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv")
        Path(str(run) + ".seg.json").unlink()
        r, _ = self.strict(ref, run, expect=1)
        self.assertIn("no segment slice is claimed", out(r))

    def test_a_slice_past_the_end_of_the_tsv_is_refused(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv", skip={("beta", 3)}, rows_extra=[row(3, 30)])
        slices = [{"name": "alpha", "first_line": 0, "end_line": 5},
                  {"name": "beta", "first_line": 5, "end_line": 10}]
        Path(str(run) + ".seg.json").write_text(json.dumps({"segments": slices}))
        r, _ = self.strict(ref, run, expect=1)
        self.assertIn("the TSV has 9 rows", out(r))


class NegativeIds(Base):
    def check(self, doc, needle):
        path = write_ids(self.tmp, doc, name="bad.ids.json")
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv")
        r = run_cli(TOOLS / "quant_quality.py", "compare", ref, run, "--strict-coverage", "--ids", path,
                    "--json", self.tmp / "doc.json")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn(needle, out(r))

    def test_no_ids_file_is_refused(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv")
        r = run_cli(TOOLS / "quant_quality.py", "compare", ref, run, "--strict-coverage",
                    "--json", self.tmp / "doc.json")
        self.assertEqual(r.returncode, 1)
        self.assertIn("--ids is required", out(r))

    def test_no_json_target_is_refused(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv")
        r = run_cli(TOOLS / "quant_quality.py", "compare", ref, run, "--strict-coverage", "--ids", self.ids_path)
        self.assertEqual(r.returncode, 1)
        self.assertIn("--json OUT.json is required", out(r))

    def test_two_run_arms_are_refused(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv")
        other = build_run(self.tmp, self.ids, name="other.tsv")
        r = run_cli(TOOLS / "quant_quality.py", "compare", ref, run, other, "--strict-coverage",
                    "--ids", self.ids_path, "--json", self.tmp / "doc.json")
        self.assertEqual(r.returncode, 1)
        self.assertIn("exactly one run arm", out(r))

    def test_a_missing_seg_tokens_is_refused(self):
        doc = ids_doc()
        del doc["seg_tokens"]
        self.check(doc, "'seg_tokens' is missing")

    def test_a_duplicate_segment_name_is_refused(self):
        self.check(ids_doc([("alpha", [1, 2, 3]), ("alpha", [4, 5, 6])]), "appears twice")

    def test_a_one_id_segment_has_no_key_and_is_refused(self):
        self.check(ids_doc([("alpha", [1])]), "at least 2 ids")

    def test_a_negative_or_string_id_is_refused(self):
        self.check(ids_doc([("alpha", [1, -2, 3])]), "non-negative integer")
        self.check(ids_doc([("alpha", [1, "2", 3])]), "non-negative integer")

    def test_an_id_past_the_recorded_vocabulary_is_refused(self):
        self.check(ids_doc([("alpha", [1, 2, 900])], vocab_size=100), ">= vocab_size 100")

    def test_a_non_object_ids_file_is_refused(self):
        path = self.tmp / "list.ids.json"
        path.write_text("[1, 2]")
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv")
        r = run_cli(TOOLS / "quant_quality.py", "compare", ref, run, "--strict-coverage", "--ids", path,
                    "--json", self.tmp / "doc.json")
        self.assertEqual(r.returncode, 1)
        self.assertIn("not a JSON object", out(r))

    def test_a_declared_capture_that_is_not_json_is_refused(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv")
        bad = self.tmp / "capture.json"
        bad.write_text("not json")
        r = run_cli(TOOLS / "quant_quality.py", "compare", ref, run, "--strict-coverage",
                    "--ids", self.ids_path, "--json", self.tmp / "doc.json", "--declared-capture", bad)
        self.assertEqual(r.returncode, 1)
        self.assertIn("not readable JSON", out(r))


class Bounds(Base):
    def test_each_bar_passes_at_the_bound_exactly(self):
        for values in ({"ppl": 100.5, "ppl_ref": 100.0}, {"kl": 0.02}, {"kl_p99": 1.0}, {"top1": 0.99}):
            r = self.gate(strict_doc(values, integrated=integrated_available()), expect=0)
            self.assertIn("QUALITY GATE PASS", out(r))

    def test_each_bar_fails_just_over_or_under_the_bound(self):
        just_over = ({"ppl": 100.5000001, "ppl_ref": 100.0}, {"kl": 0.0200000001}, {"kl_p99": 1.0000000001},
                     {"top1": 0.9899999999})
        for values in just_over:
            r = self.gate(strict_doc(values, integrated=integrated_available()), expect=1)
            self.assertIn("QUALITY GATE FAIL", out(r))

    def test_the_unrounded_number_decides_a_display_round_tie(self):
        # ppl 100.500004 against 100.0 is 0.500004%, over the bar; the printed table shows 100.500 / 100.000, whose
        # rounded delta (0.5%) passes.  The strict gate must read the document, not the table.
        values = {"ppl": 100.500004, "ppl_ref": 100.0}
        r = self.gate(strict_doc(values, integrated=integrated_available()), expect=1)
        self.assertIn("perplexity delta  limit <= 0.5%   measured", out(r))
        self.assertIn("+0.500", out(r))
        self.assertIn("FAIL", out(r))

    def test_a_signed_dppl_is_measured_not_a_magnitude(self):
        # a run better than its reference is -1.000000 and passes; the same magnitude upward is +1.000000 and fails
        down = self.gate(strict_doc({"ppl": 99.0, "ppl_ref": 100.0}, integrated=integrated_available()), expect=0)
        self.assertIn("-1.000000", out(down))
        up = self.gate(strict_doc({"ppl": 101.0, "ppl_ref": 100.0}, integrated=integrated_available()), expect=1)
        self.assertIn("+1.000000", out(up))

    def test_a_negative_kl_or_a_zero_perplexity_is_refused(self):
        self.gate(strict_doc({"kl": -0.0 - 1e-12}, integrated=integrated_available()), expect=2)
        self.gate(strict_doc({"kl_p99": -0.5}, integrated=integrated_available()), expect=2)
        self.gate(strict_doc({"ppl_ref": 0.0}, integrated=integrated_available()), expect=2)
        self.gate(strict_doc({"top1": 1.5}, integrated=integrated_available()), expect=2)


class FailClosed(Base):
    def test_an_offline_strict_document_never_clears(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv")
        r, doc = self.strict(ref, run)
        self.assertEqual(doc["integrated"]["state"], "unavailable")
        g = self.gate(doc, expect=1)
        self.assertIn("UNAVAILABLE (fail-closed)", g.stdout)
        self.assertIn("strict coverage alone is not a helper-on clearance", g.stdout)

    def test_a_document_without_the_strict_coverage_block_is_refused(self):
        doc = strict_doc({}, integrated=integrated_available())
        del doc["strict_coverage"]
        r = self.gate(strict_doc({}) | {"strict_coverage": None}, expect=2)
        self.assertIn("not a --strict-coverage document", out(r))

    def test_an_arm_without_exact_keys_is_refused(self):
        doc = strict_doc({}, integrated=integrated_available())
        doc["strict_coverage"]["arms"][1]["keys"] = "sampled"
        self.gate(doc, expect=2)

    def test_two_arms_naming_the_same_file_are_refused(self):
        doc = strict_doc({}, integrated=integrated_available())
        doc["strict_coverage"]["arms"][1]["path"] = doc["strict_coverage"]["arms"][0]["path"]
        self.gate(doc, expect=2)

    def test_arm_segment_lists_must_match_the_ids_segments(self):
        doc = strict_doc({}, integrated=integrated_available())
        doc["strict_coverage"]["arms"][0]["segments"] = ["alpha"]
        self.gate(doc, expect=2)

    def test_row_counts_must_equal_the_expected_key_total(self):
        doc = strict_doc({}, integrated=integrated_available())
        doc["strict_coverage"]["arms"][0]["rows"] = 8
        self.gate(doc, expect=2)

    def test_expected_digests_are_rechecked_by_the_gate(self):
        doc = strict_doc({"ppl": 100.0, "ppl_ref": 100.0}, integrated=integrated_available())
        self.gate(doc, "--expect-ids-sha256", "a" * 64, expect=0)
        self.gate(doc, "--expect-ids-sha256", "0" * 64, expect=2)
        doc2 = strict_doc({}, integrated=integrated_available())
        self.gate(doc2, "--expect-sha256", "b" * 64, "--expect-sha256", "0" * 64, expect=2)

    def test_available_without_pins_or_legs_is_refused(self):
        doc = strict_doc({}, integrated={"state": "available"})
        r = self.gate(doc, expect=1)
        self.assertIn("integrated.pins", out(r))
        self.assertIn("integrated.legs", out(r))

    def test_available_with_unmatched_pins_is_refused(self):
        inte = integrated_available()
        inte["pins"]["matched"] = False
        r = self.gate(strict_doc({}, integrated=inte), expect=1)
        self.assertIn("not shown to be matched", out(r))

    def test_available_with_a_leg_missing_helper_usage_or_a_pass_is_refused(self):
        inte = integrated_available()
        inte["legs"][1]["helper"] = False
        r = self.gate(strict_doc({}, integrated=inte), expect=1)
        self.assertIn("helper is False", out(r))
        inte = integrated_available()
        inte["legs"][0]["effective_pass"] = None
        r2 = self.gate(strict_doc({}, integrated=inte), expect=1)
        self.assertIn("no effective pass evidence", out(r2))

    def test_unreadable_json_is_refused_with_exit_2(self):
        path = self.tmp / "garbage.json"
        path.write_text("{not json")
        r = run_cli(TOOLS / "quant_quality_gate_check.py", "--strict-json", path)
        self.assertEqual(r.returncode, 2)
        self.assertIn("refused", out(r))


class LegacyPreserved(Base):
    def test_the_legacy_stdin_check_is_unchanged(self):
        table = ("reference: /q/ref.tsv\n"
                 "run.tsv                                  all           100 100.00%  0.00000   0.0000  1.000  1.000\n")
        r = run_cli(TOOLS / "quant_quality_gate_check.py", stdin=table)
        self.assertEqual(r.returncode, 0)
        self.assertEqual(r.stdout,
                         "perplexity delta  limit <= 0.5%   measured    +0.0000  PASS\n"
                         "KL mean           limit <= 0.02   measured    +0.0000  PASS\n"
                         "KL p99            limit <= 1.0    measured    +0.0000  PASS\n"
                         "top-1 agreement   limit >= 99.0%  measured  +100.0000  PASS\n"
                         "QUALITY GATE PASS\n")
        over = table.replace("1.000  1.000", "1.010  1.000")
        r2 = run_cli(TOOLS / "quant_quality_gate_check.py", stdin=over)
        self.assertEqual(r2.returncode, 1)
        self.assertIn("quality gate", r2.stdout.lower())
        self.assertIn("FAIL", out(r2))

    def test_the_legacy_self_comparison_is_still_refused(self):
        table = ("reference: /q/run.tsv\n"
                 "run.tsv                                  all           100 100.00%  0.00000   0.0000  1.000  1.000\n")
        r = run_cli(TOOLS / "quant_quality_gate_check.py", stdin=table)
        self.assertEqual(r.returncode, 1)
        self.assertIn("compared with itself", out(r))

    def test_the_legacy_compare_table_is_unchanged(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv")
        r = run_cli(TOOLS / "quant_quality.py", "compare", ref, run)
        self.assertEqual(r.returncode, 0)
        lines = r.stdout.splitlines()
        self.assertEqual(lines[0], "reference: " + str(ref))
        self.assertEqual(lines[1], "run                                      segment         pos    top1       KL   "
                                   "KL p99     PPL PPL ref")
        self.assertEqual(len(lines), 3, out(r))          # header, reference, one all row
        self.assertIn("all", lines[2])
        self.assertNotIn("strict coverage", out(r))

    def test_the_legacy_compare_still_rejects_a_target_mismatch(self):
        ref = build_run(self.tmp, self.ids, name="ref.tsv")
        run = build_run(self.tmp, self.ids, name="run.tsv", overrides={("beta", 2): row(2, 999)})
        r = run_cli(TOOLS / "quant_quality.py", "compare", ref, run)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not the same text", r.stderr + out(r))


if __name__ == "__main__":
    unittest.main()
