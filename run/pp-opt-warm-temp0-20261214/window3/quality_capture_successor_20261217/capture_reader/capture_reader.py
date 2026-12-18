"""Offline admission for the pinned Strata score-window evidence contract."""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import os
import re
import stat
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

SCHEMA = "strata.score_window_tap.v1"
SCHEMA_SHA256 = "c034259e7f910839a37f2d235c437fb6e6aa2f8f2ea23579533871b45d433546"
COMPARATOR_SHA256 = "ee6755c67dfb567e9c29ebc170854f9a96a574bbfb1e561f2cac221795a5b981"
ID_SHA256 = "414634dda432e4d9a6199831ae6282bea6776b082c1cb7655d3e3dc5ed14f749"
RECORDER_SHA256 = "f72fe7ff20bb860ffb4b67b948767d6374be100baf2aaf6516d7872b83aab62c"
ROOT = Path(__file__).resolve().parents[5]
RECORDER = ROOT.parent / ("Strata-wt-stack-s123-r2/logs/draft-evidence-bind-2026-12-17/"
                          "revision_full_ordered_visit_sequence/genpass_capture.py")
ARMS = ("loop_off", "loop_on")
PATHS = {"tsv": "records/scores.tsv", "receipts": "records/score_windows.jsonl",
         "transcript": "records/request_transcript.json"}
SEAL = "quality_evidence_seal.json"


class Rejected(Exception):
    """Evidence refusal, not a quality result."""

    def __init__(self, code, where):
        self.code = code
        super().__init__(f"{code}: {where}")


def require(condition, code, where):
    if not condition:
        raise Rejected(code, where)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def pinned(raw, expected, code, where):
    require(type(raw) is bytes and type(expected) is str and digest(raw) == expected, code, where)
    return raw


def _pairs(pairs):
    out = {}
    for k, v in pairs:
        require(k not in out, "DUPLICATE_KEY", k)
        out[k] = v
    return out


def _int_wire(text):
    require(text == "-1" or (text[0] != "-" and len(text) <= 20), "WIRE_INTEGER", text[:30])
    value = int(text)
    require(value < 1 << 64, "WIRE_INTEGER", text)
    return value


def _no_number(text):
    raise Rejected("WIRE_INTEGER", text[:30])


def object_bytes(raw, where, *, wire=True):
    if wire:
        require(type(raw) is bytes and raw.endswith(b"\n") and not raw.endswith((b"\r\n", b"\n\n"))
                and raw[:-1].rstrip(b" \t").endswith(b"}"),
                "WIRE_FRAMING", where)
    try:
        kw = dict(parse_int=_int_wire, parse_float=_no_number, parse_constant=_no_number) if wire else {
            "parse_constant": _no_number}
        out = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs, **kw)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise Rejected("WIRE_JSON", where) from exc
    require(type(out) is dict, "WIRE_OBJECT", where)
    return out


U = lambda x: type(x) is int and 0 <= x < 1 << 64
P = lambda x: U(x) and x > 0
S = lambda x: type(x) is int and (x == -1 or U(x))
H = lambda x: type(x) is str and re.fullmatch(r"[a-f0-9]{64}", x) is not None
N = lambda x: type(x) is str and x not in (".", "..") and re.fullmatch(r"[a-zA-Z0-9_.-]+", x) is not None
STRING = lambda x: type(x) is str


def choice(*values):
    return lambda x: type(x) is str and x in values


def b64(value):
    require(type(value) is str, "WIRE_BASE64", "not a string")
    try:
        raw = base64.b64decode(value, validate=True)
    except ValueError as exc:
        raise Rejected("WIRE_BASE64", "invalid encoding") from exc
    require(base64.b64encode(raw).decode("ascii") == value, "WIRE_BASE64", "not canonical")
    return raw


def B(value):
    b64(value)
    return True


def nullable(spec):
    return ("nullable", spec)


def array(spec):
    return ("array", spec)


def shape(value, spec, where):
    if type(spec) is dict:
        require(type(value) is dict and value.keys() == spec.keys(), "WIRE_KEYS", where)
        for key, field in spec.items():
            shape(value[key], field, f"{where}.{key}")
    elif type(spec) is tuple:
        mode, field = spec
        if mode == "array":
            require(type(value) is list, "WIRE_TYPE", where)
            for i, item in enumerate(value):
                shape(item, field, f"{where}[{i}]")
        elif value is not None:
            shape(value, field, where)
    elif type(spec) is list:
        require(type(value) is list and len(value) == len(spec), "WIRE_TYPE", where)
        for i, (item, field) in enumerate(zip(value, spec)):
            shape(item, field, f"{where}[{i}]")
    else:
        require(spec(value), "WIRE_TYPE", where)


HEADER = dict(schema=STRING, schema_sha256=H, run_id=N, manifest_sha256=H)
PROCESS = dict(pid=P, start_ticks=U, exe_sha256=H)
ARM = choice(*ARMS)
RUN = dict(lb=U, le=U, **{"pass": U})
VISIT_PLAN = dict(stage=U, tuple=[U, U, U, S, S], runs=array(RUN))
PLAN = dict(schema=STRING, schema_sha256=H, arm=ARM, requests=array(dict(
    request_ordinal=P, kind=choice("warmup", "scored"), segment=N, gen_b64=B, score_positions=U,
    visits=array(VISIT_PLAN))))
SPAN = dict(start=U, end=P, sha256=H)
SCORE = dict(q=U, T=P, rows=P, span=SPAN, work_done_seq=P)
BIT = lambda x: U(x) and x < 2
BANK = dict(head=BIT, ar_off=BIT, sel_long=BIT, variant=choice("exec", "exec_nr"))
CAPTURE_PLAN = dict(**VISIT_PLAN, bank=BANK, T=P)
VISIT = dict(**CAPTURE_PLAN, q=U, generation=P, submit_seq=P, complete_seq=P)
OUTCOME = {"zero_claim": "zero_claims", "busy_q8k": "busy_q8k", "busy_q8_1": "busy_q8_1",
           "accepted": "accepted_replies", "timeout": "timeouts", "protocol_failure": "protocol_failures",
           "validation_failure": "validation_failures", "fallback": "fallbacks"}
TOTALS = dict(attempts=U, accepted_rows=U, **dict.fromkeys(OUTCOME.values(), U))
ATTEMPT = dict(attempt=U, helper=PROCESS, channel=N, visit=U, layer=U, row_group=U, **{"pass": U},
               branch=choice("pre_begin", "q8k", "q8_1"), outcome=choice(*OUTCOME), candidate_count=U,
               begin=nullable(dict(token=P, seq=P, claim_rows=array(U))),
               finish=nullable(dict(token=P, seq=P, validated_rows=array(U))),
               publication=nullable(dict(seq=P, visit=U, row_group=U, rows=array(U))))
RECEIPT = dict(header=HEADER, arm=ARM, plan_sha256=H, segment=N, request_ordinal=P, gen_sha256=H,
               window=U, score=SCORE, visits=array(VISIT), attempts=array(ATTEMPT), totals=TOTALS)
CAPTURE = dict(**CAPTURE_PLAN, generation=P, create_seq=P, retire_seq=nullable(P))
COMMIT = dict(id=P, stage=U, window=nullable(U), submit_seq=P, complete_seq=P)
EXCHANGE = dict(arm=ARM, segment=N, request_ordinal=P, gen_b64=B, stdout_b64=B, terminal_seq=P,
                commits=array(COMMIT))
FILE = dict(dev=U, ino=P)
EXCLUSIVE = dict(file=FILE, fd=U)
ENGINE_CLOSE = dict(file=FILE, bytes=U)
TRANSCRIPT = dict(header=HEADER, engine=PROCESS, helper=PROCESS, channel=N,
                  arms=array(dict(arm=ARM, plan_sha256=H)), warmups=array(dict(exchange=EXCHANGE, windows=array(SCORE))),
                  scored=array(dict(exchange=EXCHANGE, receipt_count=P)), captures=array(CAPTURE),
                  writer=dict(engine=PROCESS, tsv=EXCLUSIVE, receipts=EXCLUSIVE),
                  engine_final=dict(seq=P, tsv=ENGINE_CLOSE, receipts=ENGINE_CLOSE))
SEALED_FILE = dict(path=STRING, file=FILE, bytes=U, sha256=H)
SEAL_SHAPE = dict(header=HEADER, engine=PROCESS, helper=PROCESS, files=dict.fromkeys(PATHS, SEALED_FILE))


def version(obj, where):
    require(type(obj) is dict and obj.get("schema") == SCHEMA, "SCHEMA_VERSION", where)
    require(obj.get("schema_sha256") == SCHEMA_SHA256, "SCHEMA_PIN", where)


def header(obj, expected, where):
    observed = obj.get("header")
    version(observed, where)
    require(observed == expected, "HEADER_BINDING", where)


@lru_cache(maxsize=1)
def pinned_parsers():
    try:
        comparator_path = ROOT / "tools/quant_quality.py"
        qq_raw = pinned(comparator_path.read_bytes(), COMPARATOR_SHA256, "COMPARATOR_PIN", str(comparator_path))
        raw = pinned(RECORDER.read_bytes(), RECORDER_SHA256, "RECORDER_PIN", str(RECORDER))
        ids_path = ROOT / "data/quant_quality/v1/set.ids.json"
        pinned(ids_path.read_bytes(), ID_SHA256, "FROZEN_IDS_PIN", str(ids_path))
        qq = {"__name__": "_quality_comparator", "__file__": str(comparator_path)}
        exec(compile(qq_raw, str(comparator_path), "exec"), qq)
        ids = qq["read_ids_strict"](str(ids_path))
        require(ids["sha256"] == ID_SHA256, "FROZEN_IDS_PIN", str(ids_path))
    except OSError as exc:
        raise Rejected("PARSER_INPUT", str(exc)) from exc
    require(len(ids["segments"]) == 5 and all(len(s["ids"]) == 1000 for s in ids["segments"]),
            "FROZEN_IDS_COVERAGE", str(ids_path))
    # Reuse only the reviewed direct wire definitions; never import the legacy scored reader.
    names = {"CaptureError", "parse_done", "helper_counts", "_int", "_float", "request_line",
             "check_passes", "check_ids", "ENGINE_KEY", "PASSES_ALLOWED", "DONE_FIXED", "CHAIN_FIELDS",
             "FINISHES_ALLOWED", "MAX_NEW"}
    tree = ast.parse(raw, filename=str(RECORDER))
    ordinary = [node for node in tree.body if getattr(node, "name", None) in names or
                (isinstance(node, ast.Assign) and len(node.targets) == 1 and
                 getattr(node.targets[0], "id", None) in names)]
    direct = {"__name__": "_pinned_direct_gen"}
    exec(compile(ast.Module(body=ordinary, type_ignores=[]), str(RECORDER), "exec"), direct)
    return direct, qq, {s["name"]: s["ids"] for s in ids["segments"]}


def geometry(arm, devices):
    def visit(stage, hop, number, *runs):
        bounds = ((0, 30), (30, 48))[stage]
        return dict(stage=stage, tuple=[devices[stage], *bounds, hop, number],
                    runs=[{"lb": lo, "le": hi, "pass": p} for lo, hi, p in runs])
    if arm == "loop_off":
        return [visit(0, -1, -1, (0, 30, 0)), visit(1, -1, -1, (30, 48, 0))]
    return [visit(0, 0, 0, (0, 30, 0)), visit(1, 1, 0, (30, 32, 0)),
            visit(0, 2, 1, (16, 30, 1)), visit(1, 3, 1, (30, 32, 1), (32, 48, 0))]


def compare_visits(actual, expected, where):
    require([i["tuple"] for i in actual] == [i["tuple"] for i in expected], "VISIT_TUPLES", where)
    require([i["stage"] for i in actual] == [i["stage"] for i in expected], "VISIT_STAGE", where)
    require([i["runs"] for i in actual] == [i["runs"] for i in expected], "VISIT_RUNS", where)


def gen_wire(raw, where):
    match = re.fullmatch(rb"GEN ([0-9]+) ((?:[^\x00-\x20\x7f-\xff=]+=[^\x00-\x20\x7f-\xff]+ )*)([0-9]+(?:,[0-9]+)*)\n", raw)
    require(match is not None, "GEN_WIRE", where)
    try:
        return int(match[1]), [int(part) for part in match[3].split(b",")]
    except ValueError as exc:
        raise Rejected("GEN_WIRE", where) from exc


class _Preflight:
    __slots__ = ("header", "engine", "helper", "channel", "devices", "plan_hashes", "requests")


def preflight(*, run_id, manifest_bytes, manifest_sha256, plan_bytes, verify_supervisor):
    """Run before either arm sends anything. The trusted callback verifies live/common pins.

    It receives (run_id, exact_manifest_bytes) and returns (engine, helper, channel,
    (stage0_device, stage1_device)) only after verifying design §4 and contract §§1/2/5.
    Never use tap or transcript data to implement that callback.
    """
    require(N(run_id), "RUN_ID", "authorized run ID required")
    manifest = object_bytes(pinned(manifest_bytes, manifest_sha256, "MANIFEST_PIN", run_id), "manifest", wire=False)
    plan_hashes = manifest.get("arm_plan_sha256")
    shape(plan_hashes, dict.fromkeys(ARMS, H), "manifest.arm_plan_sha256")
    require(type(plan_bytes) is dict and plan_bytes.keys() == plan_hashes.keys(), "PLAN_INPUTS", run_id)
    plans = {}
    for arm in ARMS:
        plan = object_bytes(pinned(plan_bytes[arm], plan_hashes[arm], "PLAN_PIN", arm), arm)
        version(plan, arm)
        shape(plan, PLAN, arm)
        require(plan["arm"] == arm, "PLAN_ARM", arm)
        plans[arm] = plan
    require(callable(verify_supervisor), "SUPERVISOR_PREFLIGHT", "independent verifier required")
    try:
        engine, helper, channel, devices = verify_supervisor(run_id, manifest_bytes)
    except Exception as exc:
        raise Rejected("SUPERVISOR_PREFLIGHT", "independent verification did not succeed") from exc
    for process in (engine, helper):
        shape(process, PROCESS, "verified process")
    require(engine["pid"] != helper["pid"] and N(channel), "PROCESS_BINDING", run_id)
    require(type(devices) is tuple and len(devices) == 2 and all(map(U, devices)) and devices[0] != devices[1],
            "DEVICE_BINDING", run_id)
    direct, _, frozen = pinned_parsers()
    requests = {}
    for arm, passes in zip(ARMS, (1, 2)):
        previous = 0
        scored_names = []
        for req in plans[arm]["requests"]:
            ordinal = req["request_ordinal"]
            require(ordinal > previous and ordinal not in requests, "PLAN_ORDINAL", arm)
            previous = ordinal
            segment = req["segment"]
            gen = b64(req["gen_b64"])
            max_new, ids = gen_wire(gen, f"plan request {ordinal}")
            if req["kind"] == "scored":
                require(segment in frozen and gen == (direct["request_line"](
                    {"name": segment, "ids": frozen[segment]}, passes) + "\n").encode("ascii") and
                    req["score_positions"] == len(frozen[segment]) - 1, "PLAN_FROZEN_GEN", segment)
                compare_visits(req["visits"], geometry(arm, devices), f"plan {arm}/{segment}")
                scored_names.append(segment)
            else:
                require(req["score_positions"] == 0 and not req["visits"], "PLAN_WARMUP", segment)
            requests[ordinal] = (arm, req, gen, max_new, ids)
        require(scored_names == list(frozen), "PLAN_SEGMENT_COVERAGE", arm)
    require(sorted(requests) == list(range(1, len(requests) + 1)), "PLAN_ORDINAL", "global sequence")
    ready = _Preflight()
    ready.header = dict(schema=SCHEMA, schema_sha256=SCHEMA_SHA256, run_id=run_id, manifest_sha256=manifest_sha256)
    ready.engine, ready.helper, ready.channel, ready.devices = dict(engine), dict(helper), channel, devices
    ready.plan_hashes, ready.requests = dict(plan_hashes), requests
    return ready


def _file_id(st):
    return {"dev": st.st_dev, "ino": st.st_ino}


def _open_at(stack, name, flags, code, directory=None):
    try:
        fd = os.open(name, flags | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=directory)
    except OSError as exc:
        raise Rejected(code, str(name)) from exc
    stack.callback(os.close, fd)
    return fd


def _read_original(stack, records, name, code, expected=None):
    fd = _open_at(stack, name, os.O_RDONLY | os.O_NONBLOCK, code, records)
    try:
        before = os.fstat(fd)
        require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1, code, name)
        if expected is not None:
            require(_file_id(before) == expected["file"], "FILE_IDENTITY", name)
            require(before.st_size == expected["bytes"], "SEALED_BYTES", name)
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(fd)
        current = os.stat(name, dir_fd=records, follow_symlinks=False)
    except OSError as exc:
        raise Rejected(code, name) from exc
    def witness(st):
        return (st.st_mode, st.st_dev, st.st_ino, st.st_nlink, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    require(witness(before) == witness(after) == witness(current) and len(raw) == before.st_size,
            "FILE_CHANGED", name)
    if expected is not None:
        require(digest(raw) == expected["sha256"], "SEALED_HASH", name)
    return raw


def _sealed_bytes(run_dir, ready, trusted_seal_bytes):
    if type(trusted_seal_bytes) is bytes and any(
            marker in trusted_seal_bytes.split(b"\n", 1)[0].split()
            for marker in (b"SCORE_WINDOW", b"STRATA_WINDOW_PLAN_EVIDENCE")):
        raise Rejected("LEGACY_QUALITY_INPUT", "legacy evidence is not a trusted seal")
    require(type(trusted_seal_bytes) is bytes and trusted_seal_bytes, "MISSING_SEAL", "trusted supervisor seal")
    seal = object_bytes(trusted_seal_bytes, "trusted seal")
    if {"score_join", "raw_scored_windows", "STRATA_WINDOW_PLAN_EVIDENCE", "SCORE_WINDOW"} & seal.keys():
        raise Rejected("LEGACY_QUALITY_INPUT", "legacy join is not a trusted seal")
    header(seal, ready.header, "seal")
    shape(seal, SEAL_SHAPE, "seal")
    require((seal["engine"], seal["helper"]) == (ready.engine, ready.helper), "PROCESS_BINDING", "seal")
    for key, path in PATHS.items():
        require(seal["files"][key]["path"] == path, "SEALED_PATH", key)
    with ExitStack() as stack:
        root = _open_at(stack, run_dir, os.O_RDONLY | os.O_DIRECTORY, "RUN_DIRECTORY")
        records = _open_at(stack, "records", os.O_RDONLY | os.O_DIRECTORY, "RECORDS_DIRECTORY", root)
        raw = _read_original(stack, records, SEAL, "MISSING_OR_UNSAFE_SEAL")
        require(raw == trusted_seal_bytes, "SEAL_MISMATCH", "published seal differs from supervisor copy")
        members = {k: _read_original(stack, records, path.split("/")[1], "SEALED_MEMBER", seal["files"][k])
                   for k, path in PATHS.items()}
    return seal, members


def _receipts(raw, ready):
    require(raw.endswith(b"\n"), "RECEIPT_FRAMING", "missing complete JSONL stream")
    receipts = {}
    previous = (0, 0)
    for lineno, line in enumerate(raw[:-1].split(b"\n"), 1):
        where = f"receipt {lineno}"
        require(line.strip() and not line.endswith(b"\r"), "RECEIPT_FRAMING", where)
        if line.startswith((b"SCORE_WINDOW ", b"STRATA_WINDOW_PLAN_EVIDENCE")):
            raise Rejected("LEGACY_QUALITY_INPUT", where)
        rec = object_bytes(line + b"\n", where)
        header(rec, ready.header, where)
        shape(rec, RECEIPT, where)
        ordinal, window = key = (rec["request_ordinal"], rec["window"])
        require(key > previous and window == len(receipts.get(ordinal, ())), "RECEIPT_ORDER", where)
        previous = key
        receipts.setdefault(ordinal, []).append(rec)
    return receipts


def _transcript(raw, ready, seal):
    out = object_bytes(raw, "transcript")
    header(out, ready.header, "transcript")
    shape(out, TRANSCRIPT, "transcript")
    require((out["engine"], out["helper"], out["channel"]) == (ready.engine, ready.helper, ready.channel),
            "PROCESS_BINDING", "transcript")
    require(out["arms"] == [dict(arm=a, plan_sha256=ready.plan_hashes[a]) for a in ARMS],
            "TRANSCRIPT_PLAN_JOIN", "arm pins")
    writer, final = out["writer"], out["engine_final"]
    require(writer["engine"] == ready.engine and writer["tsv"]["fd"] != writer["receipts"]["fd"],
            "EXCLUSIVE_WRITER", "engine or descriptors")
    for key in ("tsv", "receipts"):
        require(writer[key]["file"] == seal["files"][key]["file"], "EXCLUSIVE_WRITER", key)
        require(final[key] == {k: seal["files"][key][k] for k in ("file", "bytes")}, "ENGINE_CLOSE", key)
    files = {(seal["files"][k]["file"]["dev"], seal["files"][k]["file"]["ino"]) for k in PATHS}
    require(len(files) == len(PATHS),
            "EXCLUSIVE_WRITER", "artifact identities are not distinct")
    return out


def _stdout(exchange, ids, max_new, scored, direct, where):
    raw = b64(exchange["stdout_b64"])
    require(raw.endswith(b"\n") and b"\r" not in raw, "STDOUT_FRAMING", where)
    lines = raw[:-1].split(b"\n")
    require(not any(l.startswith(b"ERR") for l in lines), "REQUEST_ERR", where)
    require(sum(l.startswith(b"DONE") for l in lines) == 1 and lines[-1].startswith(b"DONE "),
            "REQUEST_TERMINAL", where)
    tokens, resume, reused, last = 0, False, False, None
    for line in lines[:-1]:
        if re.fullmatch(rb"T [0-9]+", line):
            tokens += 1
            require(tokens <= max_new, "EXTRA_RESPONSE", where)
        elif re.fullmatch(rb"LP -?[0-9.eE+]+(?: [0-9]+:-?[0-9.eE+]+)*", line) and last == b"T":
            pass
        elif line == b"RESUME 0" and not resume and last is None:
            resume = True
        elif line == b"REUSED 0" and not reused and tokens == 0:
            reused = True
        elif re.fullmatch(rb"PP [0-9]+ [0-9]+ [0-9]+ [0-9.]+", line) and not reused and tokens == 0:
            pass
        elif line.startswith((b"RESUME ", b"REUSED ")):
            raise Rejected("PROMPT_REUSE_OR_EXTRA_RESPONSE", where)
        else:
            raise Rejected("EXTRA_RESPONSE", where)
        last = line.split(b" ", 1)[0]
    try:
        done = direct["parse_done"](lines[-1].decode("ascii"))
    except (UnicodeError, direct["CaptureError"], ValueError) as exc:
        raise Rejected("INVALID_DONE", where) from exc
    require(done["finish"] in ("stop", "length") and done["resume"] == 0 and done["prompt_tokens"] == len(ids)
            and done["generated"] == tokens and (not scored or tokens == 1), "INVALID_DONE", where)


def _stamp(events, seq, where, shared=None):
    require(seq not in events or (shared is not None and events[seq] == shared), "ENGINE_EVENT_REUSE", where)
    events[seq] = shared


def _captures(transcript, ready, events):
    out = {}
    previous = 0
    cutoff = transcript["engine_final"]["seq"]
    for cap in transcript["captures"]:
        gen, create, retire = (cap[k] for k in ("generation", "create_seq", "retire_seq"))
        require(gen > previous and create < cutoff and (retire is None or create < retire < cutoff),
                "CAPTURE_HISTORY", str(gen))
        previous = gen
        _stamp(events, create, "capture creation")
        if retire is not None:
            _stamp(events, retire, "capture retirement")
        stage = cap["stage"]
        require(stage < len(ready.devices), "CAPTURE_HISTORY", str(gen))
        lb, le = ((0, 30), (30, 48))[stage]
        require(cap["tuple"][:3] == [ready.devices[stage], lb, le] and cap["runs"] and
                all(lb <= r["lb"] < r["le"] <= le for r in cap["runs"]), "CAPTURE_HISTORY", str(gen))
        out[gen] = cap
    return out


def _visits(rec, plan, captures, after, terminal, cutoff, events, where):
    visits, score = rec["visits"], rec["score"]
    compare_visits(visits, plan["visits"], where)
    for v in visits:
        submit, complete = v["submit_seq"], v["complete_seq"]
        require(after < submit, "SCORED_PRELAUNCH_OR_OVERLAP", where)
        require(v["q"] == score["q"] and v["T"] == score["T"], "VISIT_FITTED_WINDOW", where)
        require(submit < complete < min(terminal, cutoff), "VISIT_COMPLETION", where)
        cap = captures.get(v["generation"])
        require(cap is not None and cap["create_seq"] < submit and
                (cap["retire_seq"] is None or submit < cap["retire_seq"]) and
                all(v[k] == cap[k] for k in CAPTURE_PLAN), "CAPTURE_GENERATION", where)
        _stamp(events, submit, where)
        _stamp(events, complete, where)
        after = complete
    return after


def _attempts(rec, ready, tokens, events, where):
    totals = dict.fromkeys(TOTALS, 0)
    groups = {}
    unsafe = None
    for i, a in enumerate(rec["attempts"]):
        totals["attempts"] += 1
        outcome, branch, count = (a[k] for k in ("outcome", "branch", "candidate_count"))
        totals[OUTCOME[outcome]] += 1
        require(a["attempt"] == i and (a["helper"], a["channel"]) == (ready.helper, ready.channel),
                "HELPER_ATTEMPT_IDENTITY", where)
        visit, layer, p = key = (a["visit"], a["layer"], a["pass"])
        require(visit < len(rec["visits"]), "HELPER_ATTEMPT_VISIT", where)
        v = rec["visits"][visit]
        require(any(r["pass"] == p and r["lb"] <= layer < r["le"] for r in v["runs"]),
                "HELPER_ATTEMPT_RUN", where)
        require(a["row_group"] == groups.get(key, 0), "HELPER_ROW_GROUP", where)
        groups[key] = a["row_group"] + 1
        begin, finish, publication = (a[k] for k in ("begin", "finish", "publication"))
        if outcome == "zero_claim" or outcome.startswith("busy_"):
            require((begin, finish, publication) == (None, None, None), "HELPER_BRANCH_WITNESS", where)
            require((branch == "pre_begin" and count == 0) if outcome == "zero_claim" else
                    (branch == outcome[5:] and count > 0), "HELPER_BRANCH_WITNESS", where)
        if outcome == "accepted":
            require(branch != "pre_begin" and count > 0 and all(x is not None for x in (begin, finish, publication)),
                    "HELPER_DELIVERY", where)
            rows = begin["claim_rows"]
            require(len(rows) == len(set(rows)) == count and rows == finish["validated_rows"] == publication["rows"],
                    "HELPER_ROWS", where)
            require(begin["token"] == finish["token"] and begin["token"] not in tokens,
                    "HELPER_TOKEN", where)
            require((publication["visit"], publication["row_group"]) == (visit, a["row_group"]) and
                    v["submit_seq"] <= begin["seq"] < finish["seq"] < publication["seq"] < v["complete_seq"],
                    "HELPER_PUBLICATION", where)
            if begin["seq"] != v["submit_seq"]:
                _stamp(events, begin["seq"], where)
            _stamp(events, finish["seq"], where)
            _stamp(events, publication["seq"], where)
            tokens.add(begin["token"])
            totals["accepted_rows"] += len(rows)
        elif outcome != "zero_claim":
            require(publication is None, "HELPER_PUBLICATION", where)
            unsafe = unsafe or outcome
    require(totals == rec["totals"], "HELPER_TOTALS", where)
    require(unsafe is None, f"HELPER_{unsafe.upper()}" if unsafe else "HELPER_FAILURE", where)
    return totals["accepted_replies"], totals["accepted_rows"]


def _commits(exchange, windows, visits_done, previous_id, previous_terminal, events, where):
    terminal = exchange["terminal_seq"]
    result = [set() for _ in windows]
    for c in exchange["commits"]:
        cid, stage, window, submit, complete = (c[k] for k in ("id", "stage", "window", "submit_seq", "complete_seq"))
        require(cid > previous_id, "COMMIT_ID", where)
        previous_id = cid
        require(stage in (0, 1), "COMMIT_ASSIGNMENT", where)
        require(previous_terminal < submit < complete < terminal, "COMMIT_COMPLETION", where)
        _stamp(events, submit, where)
        _stamp(events, complete, where, shared=(terminal, stage))
        if window is not None:
            require(window < len(windows) and stage in (0, 1) and stage not in result[window], "COMMIT_ASSIGNMENT", where)
            require((not visits_done or visits_done[window] < submit) and complete < windows[window]["work_done_seq"],
                    "COMMIT_WINDOW_ORDER", where)
            result[window].add(stage)
    require(all(stages == {0, 1} for stages in result), "MISSING_WINDOW_COMMIT", where)
    require(all(previous_terminal < w["work_done_seq"] < terminal for w in windows), "WINDOW_WORK", where)
    for w in windows:
        _stamp(events, w["work_done_seq"], where)
    return previous_id


def _span(score, tsv, cursor, ids, qq, where):
    q, width, count, span = (score[k] for k in ("q", "T", "rows", "span"))
    require(q + width < len(ids) and width == count, "SCORE_ROW_COUNT", where)
    start, end = span["start"], span["end"]
    require(start == cursor and start < end <= len(tsv), "SPAN_ACCOUNTING", where)
    raw = tsv[start:end]
    require(digest(raw) == span["sha256"], "SPAN_HASH", where)
    require(raw.endswith(b"\n") and b"\r" not in raw and raw.count(b"\n") == width,
            "TSV_ROW_FRAMING", where)
    for i, line in enumerate(raw[:-1].split(b"\n")):
        try:
            row = qq["parse_row"](PATHS["tsv"], i + 1, line.decode("ascii"))
        except (UnicodeError, ValueError, qq["StrictError"]) as exc:
            raise Rejected("TSV_ROW", where) from exc
        require((row["q"], row["target"]) == (q + i, ids[q + i + 1]), "FROZEN_ROW_KEYS", where)
    return end, raw


def admit(run_dir, ready, *, trusted_seal_bytes):
    """Return per-arm immutable scored TSV segments only after both arms fully verify.

    The caller obtains exact seal bytes from the trusted supervisor, not an
    untrusted directory. No writes, sends, prefix return, or comparator run.
    """
    require(type(ready) is _Preflight, "PREFLIGHT_REQUIRED", "both arms")
    seal, members = _sealed_bytes(run_dir, ready, trusted_seal_bytes)
    transcript = _transcript(members["transcript"], ready, seal)
    receipts = _receipts(members["receipts"], ready)
    cutoff = transcript["engine_final"]["seq"]
    events = {cutoff: None}
    captures = _captures(transcript, ready, events)
    direct, qq, _ = pinned_parsers()
    exchanges = {}
    for kind, path in (("warmup", "warmups"), ("scored", "scored")):
        prev = 0
        for item in transcript[path]:
            ordinal = item["exchange"]["request_ordinal"]
            require(ordinal > prev and ordinal not in exchanges, "TRANSCRIPT_ORDINAL", path)
            prev = ordinal
            exchanges[ordinal] = (kind, item)
    require(exchanges.keys() == ready.requests.keys(), "TRANSCRIPT_COVERAGE", "global ordinals")
    require(receipts.keys() == {o for o, (_, p, _, _, _) in ready.requests.items() if p["kind"] == "scored"},
            "RECEIPT_COVERAGE", "scored ordinals")
    cursor = previous_terminal = previous_commit = warmup_rows = 0
    tokens = set()
    result = {arm: {} for arm in ARMS}
    for ordinal in sorted(ready.requests):
        arm, plan, gen, max_new, ids = ready.requests[ordinal]
        kind, item = exchanges[ordinal]
        ex = item["exchange"]
        terminal = ex["terminal_seq"]
        where = f"request {ordinal} ({arm}/{plan['segment']})"
        require((kind, ex["arm"], ex["segment"], b64(ex["gen_b64"])) ==
                (plan["kind"], arm, plan["segment"], gen), "REQUEST_JOIN", where)
        require(previous_terminal < terminal < cutoff, "TERMINAL_ORDER", where)
        _stamp(events, terminal, where)
        scored = kind == "scored"
        _stdout(ex, ids, max_new, scored, direct, where)
        visits_done, accepted_replies, accepted_rows, q = [], 0, 0, 0
        if scored:
            scored_receipts = receipts[ordinal]
            require(len(scored_receipts) == item["receipt_count"], "RECEIPT_COUNT", where)
            windows = []
            after = previous_terminal
            for rec in scored_receipts:
                loc = f"{where} window {rec['window']}"
                require((rec["arm"], rec["plan_sha256"], rec["segment"], rec["gen_sha256"]) ==
                        (arm, ready.plan_hashes[arm], plan["segment"], digest(gen)), "RECEIPT_JOIN", loc)
                score = rec["score"]
                require(score["q"] == q and q + score["T"] <= plan["score_positions"], "SCORE_COVERAGE", loc)
                q += score["T"]
                after = _visits(rec, plan, captures, after, terminal, cutoff, events, loc)
                visits_done.append(after)
                replies, rows = _attempts(rec, ready, tokens, events, loc)
                accepted_replies += replies
                accepted_rows += rows
                windows.append(score)
            require(q == plan["score_positions"], "SCORE_COVERAGE", where)
            require(accepted_replies > 0 and accepted_rows > 0, "NO_CREDITED_HELPER_ROWS", where)
        else:
            windows = item["windows"]
        previous_commit = _commits(ex, windows, visits_done, previous_commit, previous_terminal, events, where)
        previous_terminal = terminal
        parts = []
        for score in windows:
            cursor, raw = _span(score, members["tsv"], cursor, ids, qq, where)
            if scored:
                parts.append(raw)
            else:
                warmup_rows += score["rows"]
        if scored:
            result[arm][plan["segment"]] = b"".join(parts)
    require(cursor == len(members["tsv"]), "SPAN_ACCOUNTING", "unclaimed EOF bytes")
    return MappingProxyType({arm: MappingProxyType(segments) for arm, segments in result.items()}), warmup_rows
