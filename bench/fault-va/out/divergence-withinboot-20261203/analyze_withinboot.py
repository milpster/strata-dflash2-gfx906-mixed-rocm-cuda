#!/usr/bin/env python3
"""analyze_withinboot.py - read-only analyzer for the within-boot repeat window.

usage: analyze_withinboot.py --elog PATH --run DIR [--run DIR ...]
                             [--spec-trace PATH] [--first-logits PATH] [--aux-off]
                             [--baseline-run DIR [--baseline-elog PATH]] ...

--aux-off says the runner injected none of the aux env keys (--aux-dumps off): the
first-logits and spec-trace sections are then SKIPPED and say so. Never read a file
just because one sits at a default path - that is how the 2026-12-04 ids window
printed the 2026-12-03 DIV-A1 artifacts as its own (journal eea0fbfa7c). The default
paths themselves are <window>/logs/<KEY>-spectrace.txt / -firstlogits.txt, KEY taken
from the --elog basename, so they always belong to this boot.

Reads the engine log (null bytes stripped inside each request's byte window), the driver records
of every run directory, and the two trace artifacts the engine writes, and reports:

  a. one row per request: label, kind (cold/warm), response sha (16 chars), wall, elog window,
     prefill counter keys and the conversation-cache park/restore events in its window;
  b. the per-chunk prefill counters inside each request's elog_start/elog_end byte window, keyed
     (REQUEST, pass, relative chunk, gpu). The line shape is
       strata prefill timing: chunk N gpu=G MMQ groups gate/up X down Y | sum(maxr) ... |
       sum(ngx) ... | experts E blobs B ... | helper-held H pairs ...
     KEYING (C8, oracle review of the verdict s5.2/L1): the chunk number is a BOOT-WIDE counter,
     not a per-request one. A warm send that ends in a thinking wrap-up re-reads the prompt in a
     SECOND engine request, and that read's counters continue the numbering (DIV-A1 send 5 logged
     its 535-token wrap read as chunk 9). Keying on the raw chunk number therefore filed a wrap
     read as "pass 0" and reported 16 present->absent keys against the cold send. The key is now
     (request index within the send, pass within that request, chunk relative to the pass start,
     gpu): the prompt line TERMINATES an engine request (measured order: counters, then the
     request's own prompt line), so counters before prompt line k belong to request k, and a chunk
     number that does not advance starts a new pass. Request 0 pass 0 is the request's own prompt;
     request >= 1 is a wrap-up read and is reported on its own, never mixed into pass 0;
  c. every request pair compared on REQUEST-0 PASS-0 counters: number of differing keys and the
     FIRST differing key (lowest chunk). This is the primary detector (oracle review s4). A key
     present on both sides with a different token count is a chunk-shape difference and is counted
     separately, not as a routing divergence;
  d. the same request-0 pass-0 comparison against --baseline-run records (cold-vs-cold, s3.3);
  e. the response shas grouped: identical vs divergent, all sends and warm sends separately, AND
     THE RETRY COUNT. A retry is the engine RE-RUNNING a prefill that produced non-finite logits
     in a PROMPT window (the elog prints "non-finite logits (#879) in a prompt window"): the race
     firing. ANY retry is a window FAIL on its own, whatever the shas say (oracle ruling
     2026-12-04, journal f7bd18d66f). The pass that produced a reply is the LAST pass of its send,
     never the failed first pass. A retry re-reads the SAME prompt, so it is told apart from a
     thinking wrap-up read (a different, longer prompt) by comparing the two prompt-line totals;
     f2. DECODE NON-FINITE, a SEPARATE count, printed ALWAYS. nonfinite_hit is also called from the
     decode paths (generate.cpp:22111 "decode", :22676 "first decode"), and a decode non-finite is
     NOT a retry: counting it as one would record a FALSE CAUSE. It still FAILS the window, and the
     elog line says so, but no prompt-window retry is claimed for it;
  f. the first-logits dumps: the engine writes <path>.<n>, one per first window, so a send with a
     thinking wrap-up produces two. Each dump is listed with its size, and every pair is compared
     by max |delta|, the TOP-5-RESTRICTED max |delta|, argmax agreement, top-5 overlap, and the
     TOP-1 MARGIN (logit[argmax] - runner-up) of each dump against the delta at those positions
     (C9, oracle review of the verdict s1.4: a surviving argmax is only evidence of robustness if
     the margin exceeds the perturbation). generate.cpp:23452-23466;
  g. the spec trace: per-request marker '# request prompt <n> df2 <d> spec <S>' and one line per
     timed round ending in the committed token ids. Per send: rounds, the first round whose
     committed ids differ from send 1, and the ids at that round (generate.cpp:23129, 22992-23002).
     Rounds are traced only from the second window, so the FIRST generated token is only in the
     logits dump, never in the trace.

  h. the logits dump (--logits-dump PATH, STRATA_LOGITS_DUMP): one record per verify window,
     {int32 magic "LOGS", int32 T, int32 n_vocab, int32 record, int64 position} then T x n_vocab
     float32 rows, appended and flushed per record (verify.cpp:3673-3700 at build commit
     321023f602). Records are segmented into sends by a position restart (within a send pos0
     strictly increases; a new send restarts at the prompt end). Reported per the oracle's G-reads:
     G1 the same-record byte equality of every warm send pair (record 0 is the 5-token read), G2
     the first differing (record, row, byte offset) for each differing pair, G4 the rows whose top-1
     margin is below the measured top-5 delta ceiling (0.48) = the predicted flip sites, per send
     and per record/round, and G3 a best-effort argmax-vs-trace alignment.

Measured fact this file must handle: a warm request (conversation-cache resume) prints NO
per-chunk prefill counters, only "prompt N tokens = R reused + X read". Such a request has an
empty counter map and every pair with it is reported as NOT COMPARABLE rather than as equal.
That is a property of this pin (28c31860); do not read it as a law about warm requests. A read
LONGER than --short-read (64 tokens) does print counters - in the wrap-up request.

Read-only: opens files for reading only. Never starts, stops or signals anything.
"""
from __future__ import annotations

import argparse
import array
import glob
import hashlib
import heapq
import json
import os
import re
import struct
import sys

# numpy is used for the dump reader (a 5 GB file of f32 rows must not be walked in Python); the
# module falls back to a pure-Python path so the analyzer still runs without it.
try:
    import numpy as np
except Exception:      # noqa: BLE001 - any import failure means: use the slow path
    np = None

COUNTER_RE = re.compile(
    r"strata prefill timing: chunk (\d+) gpu=(\d+) MMQ groups gate/up (\d+) down (\d+)"
    r" \| sum\(maxr\) gate/up (\d+) down (\d+)"
    r" \| sum\(ngx\) gate/up (\d+) down (\d+)"
    r" \| experts (\d+) blobs (\d+)"
)
TOKENS_RE = re.compile(r"strata prefill timing: chunk (\d+) tokens (\d+)")
HELPER_RE = re.compile(r"\| helper-held (\d+) pairs")
PROMPT_RE = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read")
GEN_RE = re.compile(r"(\d+) generated in")
# THE RETRY MARKER (oracle ruling 2026-12-04, journal f7bd18d66f): the engine prints this when a
# PREFILL produced NON-FINITE LOGITS. The request then ends emitting nothing and the SERVE LAYER
# re-sends the request once (serve/server.py:6706-6716), which re-prefills from token 0; that
# retry pass generates the reply. So a marker in a send's window means a retry,
# and ANY retry is a window FAIL (the race fired) - never mind equal shas.
#
# NARROWED TO "prompt window" (oracle follow-up D2): nonfinite_hit is ALSO called from the DECODE
# paths (generate.cpp:22111 "decode", :22676 "first decode"; the oracle cited :22935/:23510, which
# are unrelated lines in this tree - the CALL SITES above are the verified ones). A decode
# non-finite is NOT a retry
# and must never be given a retry's cause: counting it as one would record a FALSE CAUSE for a real
# failure. The FAIL direction is unchanged - a decode non-finite still fails the window (see
# DECODE_NF_RE below) - but the recorded cause is now true.
RETRY_RE = re.compile(r"non-finite logits \(#879\) in a prompt window")
# A non-finite in a DECODE window: a window FAIL that is NOT a retry (no re-prefill, no second pass).
DECODE_NF_RE = re.compile(r"non-finite logits \(#879\) in a (first )?decode window")
# THE CATCH-ALL (oracle follow-up D2 residual). RETRY_RE and DECODE_NF_RE together classify only the
# SERVE window emitters. Two more (#879) emitters match NEITHER: the BATCH path ("strata batch:
# non-finite logits (#879) in slot %d", generate.cpp:17647/:17949/:18096) and the opt-in TAIL RETRY
# ("... (#879) tail retry: ...", :21355/:21366/:21373 - the oracle cited :21350/:21372/:21386, which
# are the gate flag, a bool and a cast in this tree). Both are INERT in this arm (no batch, no
# --prompt-window-retry), but without a catch-all flipping --prompt-window-retry or running a batch
# window would silently print "PASS SIGNAL: no retry" over a real non-finite failure. So EVERY event
# must be classified, and an unclassified one takes the FAIL branch.
#
# COUNT EVENTS, NOT LINES (measured on RACEIDS1W, 2026-12-05): ONE non-finite event prints THREE
# "(#879)" lines - the detection line ("in a <name> window at position", "in slot N at position",
# "tail retry: N tokens from"), a "context:" line and an "after non-finite logits (#879)" line
# (generate.cpp:15202, :15207, :19222). The elog holds 3 such lines for its 1 event, so a raw
# ANY_NF_RE.findall would read 3 against 1 classified and report 2 PHANTOM unclassified events.
#
# SO THE ACCOUNTING IS LINES MINUS FOLLOW-ONS (fail-closed): every "(#879)" line is either a known
# FOLLOW-ON of an already-detected event (NF_FOLLOWON_RE) or it must stand for a classified event.
# unclassified = raw_lines - followon_lines - (retries + decode_nf).
# An emitter shape nobody enumerated lands in `unclassified` and FAILS the window - it can never
# slip through as 0 == 0 the way a whitelist of known shapes would (that is the whole point of the
# catch-all: a NEW shape must fail loudly, not silently pass).
ANY_NF_RE = re.compile(r"non-finite logits \(#879\)")
# The lines an event emits AFTER its detection line: the pressure "context:", the post-abort
# "after non-finite logits (#879): ..." and the two tail-retry outcome lines ("the batched tail
# read came through" / "met non-finite logits too"). Disjoint from the detection shapes.
NF_FOLLOWON_RE = re.compile(
    r"non-finite logits \(#879\) context:"
    r"|after non-finite logits \(#879\)"
    r"|non-finite logits \(#879\) tail retry: the batched tail read")
# THE BOOT MARKER: an engine log can span two boots (the 2026-12-04 ids window did: 11 prompt
# lines total, 9 in boot 2). Prompt lines are counted from the LAST one or the count is wrong.
BOOT_RE = re.compile(r"engine started")

MARKER_RE = re.compile(r"^# request prompt (\d+) df2 (\d+) spec (\d+)\s*$")
ROUND_RE = re.compile(r"^R (\d+) (\d+) (\d+) (\d+) ([\d.]+) (\d+) (\d+) \|")

FIELDS = ("groups_gu", "groups_dn", "maxr_gu", "maxr_dn",
          "ngx_gu", "ngx_dn", "experts", "helper_pairs", "tokens")

# the conversation-cache events that separate a RAM restore from a disk restore (the strings are
# in the pinned binary; sends 2..8 are not identical conditions, see review C6)
CACHE_EVENTS = (
    ("ram_restore", re.compile(r"conversation cache: restored \d+ tokens \((?!from disk)")),
    ("disk_restore", re.compile(r"conversation cache: restored \d+ tokens from disk \(")),
    ("borrowed", re.compile(r"conversation cache: borrowed \d+ tokens")),
    ("skip_parking", re.compile(r"conversation cache: skip parking")),
    ("parked", re.compile(r"conversation cache: parked to disk only")),
    ("disk_park", re.compile(r"conversation cache: disk park streamed")),
    ("disk_park_skip", re.compile(r"conversation cache: disk park skipped")),
    ("idle_skip", re.compile(r"conversation cache: idle save skipped")),
)


# ----------------------------------------------------------------------------- log reading

def read_elog(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def boot_start(raw: bytes) -> int:
    """Byte offset of the LAST 'engine started' line, 0 when the log has none.

    An engine log can span TWO boots: the 2026-12-04 ids window has 11 prompt lines whole-file and
    9 in boot 2 (journal f7bd18d66f). Prompt lines must be counted from the last boot, or the count
    is 11 vs 9 and every prompt-line-based mapping is off by the earlier boot's lines.
    """
    i = raw.rfind(b"engine started")
    if i < 0:
        return 0
    j = raw.rfind(b"\n", 0, i)
    return 0 if j < 0 else j + 1

def boot_prompt_lines(raw: bytes) -> int:
    """Prompt lines in the last boot only (the count a two-boot log must be judged on)."""
    return len(PROMPT_RE.findall(window(raw, boot_start(raw), None)))

def window(raw: bytes, start, end) -> str:
    """One request's slice of the RAW log, then the nulls stripped.

    The driver records elog_start/elog_end as os.stat().st_size values (ab9_driver.py:153-154),
    i.e. RAW byte offsets. Nulls are removed AFTER the slice, never before: stripping first would
    shift every later offset.

    With no bounds the slice is THE LAST BOOT, never the whole file: a whole-file slice would pull
    in an earlier boot's prompt lines and counters (the 11-vs-9 count, journal f7bd18d66f).
    """
    if start is None or end is None:
        return raw[boot_start(raw):].replace(b"\0", b"").decode("utf-8", "replace")
    start = max(0, min(int(start), len(raw)))
    end = max(start, min(int(end), len(raw)))
    return raw[start:end].replace(b"\0", b"").decode("utf-8", "replace")


def parse_counters(text: str) -> dict:
    """(request, pass, relative chunk, gpu) -> the eight counters + the chunk's token count.

    Request segmentation: the engine prints a request's prefill counters and THEN its prompt line
    (measured: DIV-A1 send 5 = main prompt line, wrap counters, wrap prompt line). So a prompt line
    terminates a request and counters seen before prompt line k belong to request k.

    Pass segmentation within a request: the chunk number is a boot-wide counter, so a pass is a
    strictly advancing run per gpu; a chunk number that does not advance starts a new pass. The
    stored chunk is RELATIVE to the pass start, so two requests that begin at different absolute
    chunk numbers (1 and 9) still align on their first chunk.
    """
    out: dict = {}
    req = 0
    last_chunk: dict = {}     # gpu -> last absolute chunk seen in this request
    pass_of: dict = {}        # gpu -> current pass index in this request
    first_chunk: dict = {}    # (request, pass) -> absolute chunk of the pass start
    tokens_by_chunk: dict = {}
    for line in text.splitlines():
        if PROMPT_RE.search(line):
            req += 1
            last_chunk = {}
            pass_of = {}
            continue
        mt = TOKENS_RE.search(line)
        if mt:
            tokens_by_chunk[int(mt.group(1))] = int(mt.group(2))
            continue
        m = COUNTER_RE.search(line)
        if not m:
            continue
        chunk, gpu = int(m.group(1)), int(m.group(2))
        p = pass_of.get(gpu, 0)
        prev = last_chunk.get(gpu)
        if prev is not None and chunk <= prev:
            p += 1
        pass_of[gpu] = p
        first_chunk.setdefault((req, p), chunk)
        rel = chunk - first_chunk[(req, p)] + 1
        last_chunk[gpu] = chunk
        # groups 3..9 are groups_gu, groups_dn, maxr_gu, maxr_dn, ngx_gu, ngx_dn, experts
        # (group 10 is blobs, which the total-work reading does not need)
        vals = [int(m.group(i)) for i in range(3, 10)]
        hm = HELPER_RE.search(line)
        vals.append(int(hm.group(1)) if hm else -1)
        vals.append(tokens_by_chunk.get(chunk, -1))
        out[(req, p, rel, gpu)] = tuple(vals)
    return out


def parse_prompts(text: str) -> list:
    """Every prompt line in the window: total tokens, reused, read, generated.

    One line per engine request, in request order, so prompts[k] describes request k.
    """
    out = []
    for m in PROMPT_RE.finditer(text):
        tail = text[m.end():m.end() + 400]
        g = GEN_RE.search(tail)
        out.append({"total": int(m.group(1)), "reused": int(m.group(2)),
                    "read": int(m.group(3)), "generated": int(g.group(1)) if g else None})
    return out


def parse_cache_events(text: str) -> dict:
    counts = {}
    for name, rx in CACHE_EVENTS:
        n = len(rx.findall(text))
        if n:
            counts[name] = n
    return counts


def primary(counters: dict) -> dict:
    """(relative chunk, gpu) -> tuple, for REQUEST 0 PASS 0 (the request's own prompt)."""
    return {k[2:]: v for k, v in counters.items() if k[0] == 0 and k[1] == 0}


def reply_counters(send: dict) -> dict:
    """(relative chunk, gpu) -> tuple for the pass that PRODUCED the reply.

    Normally that is request 0 pass 0. For a RETRIED send it is the LAST pass: the engine re-ran a
    prefill that produced non-finite logits, and the RETRY - not the failed first pass - generated
    the reply (oracle ruling 2026-12-04, journal f7bd18d66f). Comparing a retried send on pass 0
    would therefore compare the FAILED pass and call it the reply.
    """
    if not send.get("retries"):
        return primary(send["counters"])
    reqs = [k[0] for k in send["counters"]]
    if not reqs:
        return {}
    last = max(reqs)
    return {k[2:]: v for k, v in send["counters"].items() if k[0] == last and k[1] == 0}

def later_passes(counters: dict) -> dict:
    """pass index (>=1) of request 0 -> {(relative chunk, gpu): tuple}."""
    out: dict = {}
    for (req, p, rel, gpu), v in counters.items():
        if req == 0 and p >= 1:
            out.setdefault(p, {})[(rel, gpu)] = v
    return out


def wrap_requests(counters: dict) -> dict:
    """request index (>=1, a wrap-up read) -> {pass: {(relative chunk, gpu): tuple}}."""
    out: dict = {}
    for (req, p, rel, gpu), v in counters.items():
        if req >= 1:
            out.setdefault(req, {}).setdefault(p, {})[(rel, gpu)] = v
    return out


def counter_counts(send: dict):
    """(request-0 pass-0 keys, request-0 later-pass keys, wrap-request keys)."""
    p0 = len(primary(send["counters"]))
    lp = sum(len(v) for v in later_passes(send["counters"]).values())
    wr = sum(len(v) for p in wrap_requests(send["counters"]).values() for v in p.values())
    return p0, lp, wr


# ----------------------------------------------------------------------------- records

def load_records(run_dir: str):
    """Every driver record json in a run directory (the per-request .meta.json files are not)."""
    recs = []
    if not os.path.isdir(run_dir):
        return recs
    for path in sorted(glob.glob(os.path.join(run_dir, "*.json"))):
        if re.search(r"-req\d+\.meta\.json$", path):
            continue
        try:
            with open(path) as f:
                rec = json.load(f)
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict) or "requests" not in rec:
            continue
        recs.append((path, rec))
    return recs


def collect(run_dirs, raw: bytes):
    sends = []
    n = 0
    for ri, rd in enumerate(run_dirs):
        for path, rec in load_records(rd):
            for q in rec.get("requests", []):
                n += 1
                seg = window(raw, q.get("elog_start"), q.get("elog_end"))
                counters = parse_counters(seg)
                prompts = parse_prompts(seg)
                if prompts:
                    cold = prompts[0]["reused"] == 0
                else:
                    cold = bool(primary(counters))
                # THE RETRY COUNT (oracle ruling 2026-12-04, journal f7bd18d66f): a non-finite
                # marker means a prefill produced non-finite logits and the serve layer re-sent
                # the request once (serve/server.py:6706-6716), re-prefilling from token 0. The
                # retry pass is the LAST pass of the send, so the reply sha belongs to it and not
                # to the failed pass 1. ANY retry means the race fired: the window FAILS, equal
                # shas or not.
                retries = len(RETRY_RE.findall(seg))
                # a DECODE non-finite is a window FAIL but NOT a retry: no re-prefill follows it,
                # so it must never be counted as a retry pass (oracle follow-up D2)
                decode_nf = len(DECODE_NF_RE.findall(seg))
                reply_pass = max(len(prompts) - 1, 0)
                # THE CROSS-CHECK THAT MAKES A WINDOW VALID (oracle follow-up D4): the PARSER
                # attributes the retry group to the LAST send of the dump (it is positional - it
                # cannot see which send retried), while THIS analyzer names the send it saw retry
                # from the driver counters. If the two names DISAGREE, the retry was NOT the
                # trailing one: it sits MID-FILE, and the window is VOID. Neither tool can detect
                # a mid-file retry on its own; this name comparison is the detector.
                sends.append({
                    "n": n,
                    "label": "run%d/%s/req%s" % (ri + 1, rec.get("arm"), q.get("index")),
                    "arm": rec.get("arm"),
                    "record": path,
                    "index": q.get("index"),
                    "wall": q.get("wall_s"),
                    "sha": q.get("response_sha256") or "",
                    "start": q.get("elog_start"),
                    "end": q.get("elog_end"),
                    "counters": counters,
                    "prompts": prompts,
                    "cache": parse_cache_events(seg),
                    "cold": cold,
                    "retries": retries,
                    "decode_nf": decode_nf,
                    "reply_pass": reply_pass,
                })
    return sends


def field_diff(a: dict, b: dict, key) -> list:
    va, vb = a.get(key), b.get(key)
    if va is None:
        return ["absent -> " + ", ".join("%s=%s" % (FIELDS[i], vb[i]) for i in range(len(vb)))]
    if vb is None:
        return ["present -> absent"]
    return ["%s %s->%s" % (FIELDS[i], va[i], vb[i]) for i in range(len(va)) if va[i] != vb[i]]


def diff_map(a: dict, b: dict):
    """(n_keys, differing keys by (chunk, gpu), chunk-shape keys).

    A key present on both sides whose chunk token count differs is a measurement-shape difference,
    not a routing divergence: it is returned separately so it cannot inflate the routing count.
    """
    keys = set(a) | set(b)
    order = lambda k: (k[0], k[1])
    shape = sorted((k for k in keys if k in a and k in b and a[k][-1] != b[k][-1]), key=order)
    diff = sorted((k for k in keys
                   if a.get(k) != b.get(k) and not (k in a and k in b and a[k][-1] != b[k][-1])),
                  key=order)
    return len(keys), diff, shape


def compare_counters(label: str, a: dict, b: dict, a_name: str, b_name: str):
    """Print one counter comparison row (plus the first few differing keys)."""
    if not a or not b:
        missing = [n for n, m in ((a_name, a), (b_name, b)) if not m]
        print("%-28s %5s %9s %-24s %s" % (
            label, "-", "-", "-", "NOT COMPARABLE: no prefill counters in " + ", ".join(missing)))
        return None
    nkeys, diff, shape = diff_map(a, b)
    if not diff:
        note = "identical"
        if shape:
            note = "identical routing; %d chunk-shape key(s) not counted" % len(shape)
        print("%-28s %5d %9d %-24s %s" % (label, nkeys, 0, "-", note))
        return {"label": label, "keys": nkeys, "diff": 0, "first": None}
    first = diff[0]
    detail = "chunk %d gpu %d: %s" % (
        first[0], first[1], "; ".join(field_diff(a, b, first)))
    print("%-28s %5d %9d %-24s %s" % (
        label, nkeys, len(diff), "chunk %d gpu %d" % (first[0], first[1]), detail))
    for k in diff[1:5]:
        print("%-28s %5s %9s %-24s %s" % (
            "", "", "", "chunk %d gpu %d" % (k[0], k[1]),
            "; ".join(field_diff(a, b, k))))
    if len(diff) > 5:
        print("%-28s %5s %9s %-24s %s" % ("", "", "", "", "... %d more" % (len(diff) - 5)))
    for k in shape[:3]:
        print("%-28s %5s %9s %-24s %s" % (
            "", "", "", "chunk %d gpu %d" % (k[0], k[1]),
            "chunk shape: tokens %s vs %s (not counted as a routing difference)"
            % (a[k][-1], b[k][-1])))
    return {"label": label, "keys": nkeys, "diff": len(diff), "first": first}


# ----------------------------------------------------------------------------- first logits

def find_dumps(base: str):
    """Every <base>.<n> the engine wrote, in n order. The engine never writes <base> itself."""
    out = []
    for path in glob.glob(base + ".*"):
        m = re.search(r"\.(\d+)$", path)
        if m and os.path.isfile(path):
            out.append((int(m.group(1)), path))
    out.sort()
    if os.path.isfile(base):
        out.append((-1, base))
    return out


def load_floats(path: str):
    a = array.array("f")
    with open(path, "rb") as f:
        data = f.read()
    a.frombytes(data[:len(data) - (len(data) % 4)])
    return a


def top_indices(vec, k: int) -> list:
    return heapq.nlargest(min(k, len(vec)), range(len(vec)), key=vec.__getitem__)


def logit_stats(a, b) -> dict:
    """Compare two logit vectors: overall and top-5-restricted delta, argmax, top-1 margins.

    The top-5 restriction answers "did the perturbation reach the region that decides the token".
    The top-1 margin (top logit minus runner-up) answers whether a surviving argmax is robust or
    lucky: if the margin exceeds the perturbation at those positions the argmax could not have
    flipped; if it does not, the stability is marginal.
    """
    n = min(len(a), len(b))
    maxd = 0.0
    for i in range(n):
        d = a[i] - b[i]
        if d < 0:
            d = -d
        if d > maxd:
            maxd = d
    am_a = top_indices(a, 1)[0] if len(a) else -1
    am_b = top_indices(b, 1)[0] if len(b) else -1
    top2_a = top_indices(a, 2)
    top2_b = top_indices(b, 2)
    ru_a = top2_a[1] if len(top2_a) > 1 else am_a
    ru_b = top2_b[1] if len(top2_b) > 1 else am_b
    margin_a = a[am_a] - a[ru_a]
    margin_b = b[am_b] - b[ru_b]
    top = set(top_indices(a, 5)) | set(top_indices(b, 5))
    top5_maxd = 0.0
    for i in top:
        if i < n:
            d = a[i] - b[i]
            if d < 0:
                d = -d
            if d > top5_maxd:
                top5_maxd = d
    k = min(5, len(a), len(b))
    overlap = len(set(top_indices(a, k)) & set(top_indices(b, k)))
    delta_am = (a[am_a] - b[am_a]) if am_a < len(b) else None
    delta_ru = (a[ru_a] - b[ru_a]) if ru_a < len(b) else None
    if am_a != am_b:
        verdict = "ARGMAX DIFFERS"
    elif min(margin_a, margin_b) > top5_maxd:
        verdict = "margin>delta: argmax stable by margin"
    else:
        verdict = "margin<=delta: argmax stability is marginal"
    return {"maxd": maxd, "top5_maxd": top5_maxd, "am_a": am_a, "am_b": am_b,
            "ru_a": ru_a, "ru_b": ru_b, "margin_a": margin_a, "margin_b": margin_b,
            "overlap": overlap, "k": k, "delta_am": delta_am, "delta_ru": delta_ru,
            "verdict": verdict}


def map_dumps(dumps, sends):
    """Assign each dump to a send, in order, by the number of prompt lines the send produced.

    A send with a thinking wrap-up is two engine requests and so two first windows. Returns
    (assignments, note) where assignments is a list of (send_or_None, role, index, path).
    """
    expected = sum(len(s["prompts"]) for s in sends)
    if dumps and expected == len(dumps):
        out = []
        k = 0
        for s in sends:
            for j in range(len(s["prompts"])):
                idx, path = dumps[k]
                k += 1
                out.append((s, "first" if j == 0 else "wrap", idx, path))
        return out, "mapped by prompt-line count (%d dumps = %d prompt lines)" % (len(dumps), expected)
    if dumps and len(dumps) == len(sends):
        out = [(s, "first", idx, path) for s, (idx, path) in zip(sends, dumps)]
        return out, ("mapped one dump per send (%d dumps, %d prompt lines: prompt-line count and "
                     "dump count disagree)" % (len(dumps), expected))
    out = []
    k = 0
    for s in sends:
        for j in range(len(s["prompts"])):
            if k >= len(dumps):
                break
            idx, path = dumps[k]
            k += 1
            out.append((s, "first" if j == 0 else "wrap", idx, path))
    while k < len(dumps):
        out.append((None, "unmapped", dumps[k][0], dumps[k][1]))
        k += 1
    return out, ("UNCERTAIN mapping: %d dumps vs %d prompt lines" % (len(dumps), expected))


# ----------------------------------------------------------------------------- spec trace

def parse_trace(path: str):
    """Blocks of the spec trace: one per engine request, in file order."""
    blocks = []
    cur = None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            m = MARKER_RE.match(line)
            if m:
                cur = {"prompt": int(m.group(1)), "df2": int(m.group(2)),
                       "spec": int(m.group(3)), "rounds": []}
                blocks.append(cur)
                continue
            if cur is None or not ROUND_RE.match(line):
                continue
            parts = line.split("|")
            ids = parts[-1].split() if parts else []
            try:
                cur["rounds"].append([int(x) for x in ids])
            except ValueError:
                continue
    return blocks


def map_blocks(blocks, sends):
    """Assign trace blocks to sends in order, verifying against each send's prompt counts."""
    per_send = [len(s["prompts"]) for s in sends]
    expected = sum(per_send)
    note = ""
    if expected != len(blocks):
        note = ("UNCERTAIN: %d trace blocks vs %d prompt lines in the elog; assigning in order"
                % (len(blocks), expected))
    out = []
    k = 0
    for s, want in zip(sends, per_send):
        got = []
        for j in range(max(want, 1)):
            if k >= len(blocks):
                break
            got.append(blocks[k])
            k += 1
        out.append((s, got))
    while k < len(blocks):
        out.append((None, [blocks[k]]))
        k += 1
    return out, note


# ----------------------------------------------------------------------------- logits dump
#
# STRATA_LOGITS_DUMP=<path> (verify.cpp:3673-3700 at build commit 321023f602). One record per
# verify window, appended and flushed AFTER that window:
#
#   off 0  int32 magic   0x53474F4C ("LOGS")
#   off 4  int32 T       rows in this window
#   off 8  int32 n_vocab vocabulary width
#   off 12 int32 record  a process-wide running index (lrec++)
#   off 16 int64 position pos0 of row 0
#   off 24 T * n_vocab float32 rows (row 0 = the window's first position)
#
# So the header is 24 bytes and the record body is T*n_vocab*4. The file is opened "wb" once per
# process (static), so records are in time order and a stale file from a previous boot would mix
# boots - the runner removes it with the traces. A send's first record is its 5-token read window
# (T=5); its decode windows follow with strictly increasing pos0, and the next send restarts at the
# prompt end, so a pos0 that does not advance starts a new send.
LOGITS_MAGIC = 0x53474F4C       # "LOGS"
LOGITS_HDR = 24                 # 4 x int32 + int64, written as separate fwrite items
# the DIV-A1 warm-warm top-5-restricted delta ceiling (0.4784, logs/DIV-A1-analysis-passfix.txt):
# a row whose top-1 margin is below this could have its argmax moved by the measured noise.
NEAR_TIE_MARGIN = 0.48


def scan_logits_records(buf):
    """Every record header and byte range in a dump, in file order, plus a note.

    Reads headers only (no bodies are copied), so a 5 GB dump costs one pass of 24-byte reads.
    """
    recs = []
    off = 0
    n = len(buf)
    while off + LOGITS_HDR <= n:
        magic, T, V, rec = struct.unpack_from("<iiii", buf, off)
        if magic != LOGITS_MAGIC:
            return recs, ("bad magic 0x%08x at offset %d after %d record(s)" % (magic, off, len(recs)))
        pos = struct.unpack_from("<q", buf, off + 16)[0]
        if T <= 0 or V <= 0:
            return recs, ("record %d at offset %d has T=%d n_vocab=%d" % (rec, off, T, V))
        rows = T * V * 4
        data = off + LOGITS_HDR
        if data + rows > n:
            return recs, ("truncated record %d at offset %d: needs %d bytes, %d left"
                          % (rec, off, rows, n - data))
        recs.append({"record": rec, "T": T, "V": V, "pos": pos,
                     "off": off, "data": data, "bytes": rows})
        off = data + rows
    return recs, ("" if off == n else "trailing %d byte(s) after the last record" % (n - off))


def split_send_groups(recs):
    """Record groups, one per send: a pos0 that does not advance starts a new group.

    Within one send every verify window starts later than the previous one; the next send begins
    again at the prompt end. (A wrap-up re-read also restarts pos0, which is why the group count is
    cross-checked against the elog's prompt lines rather than trusted silently.)
    """
    groups = []
    cur = []
    prev = None
    for r in recs:
        if prev is not None and r["pos"] <= prev:
            groups.append(cur)
            cur = []
        cur.append(r)
        prev = r["pos"]
    if cur:
        groups.append(cur)
    return groups


def send_groups_for_dump(recs, sends):
    """Assign the dump's records to sends: (groups, note), one group per send.

    The dump is written per verify window and the elog prints one prompt line per engine request,
    so the prompt-line counts are the primary alignment (the same rule map_dumps uses for the
    first-logits files): a send with a thinking wrap-up owns two engine requests and so two records.
    The pos0 restart groups are the cross-check - a new send restarts pos0 - and are the fallback
    when the counts disagree.
    """
    restarts = split_send_groups(recs)
    per_send = [max(len(s["prompts"]), 1) for s in sends]
    want = sum(per_send)
    if want == len(recs) and len(sends) == len(per_send):
        groups = []
        k = 0
        for n in per_send:
            groups.append(recs[k:k + n])
            k += n
        if len(restarts) == len(groups):
            return groups, ""
        return groups, ("aligned the %d record(s) to %d send(s) by the elog's %d prompt line(s);"
                        " pos0 restart groups number %d and disagree with that split"
                        % (len(recs), len(groups), want, len(restarts)))
    return restarts, ("UNCERTAIN: %d pos0 group(s), %d record(s), %d send(s), %d prompt line(s);"
                      " using the pos0 groups" % (len(restarts), len(recs), len(sends), want))


def record_digest(buf, rec, chunk=1 << 20):
    """sha256 of one record's logit bytes (the header's record index is excluded by design)."""
    h = hashlib.sha256()
    mv = memoryview(buf)
    o = rec["data"]
    end = o + rec["bytes"]
    while o < end:
        h.update(mv[o:min(o + chunk, end)])
        o += chunk
    return h.hexdigest()


def first_record_difference(buf, ra, rb):
    """(row, col, byte offset inside the body) of the first differing byte, or None if equal."""
    n = min(ra["bytes"], rb["bytes"])
    mv = memoryview(buf)
    if np is not None:
        a = np.frombuffer(mv, dtype=np.uint8, count=n, offset=ra["data"])
        b = np.frombuffer(mv, dtype=np.uint8, count=n, offset=rb["data"])
        idx = np.flatnonzero(a != b)
        if not len(idx):
            return None if ra["bytes"] == rb["bytes"] else (None, None, min(ra["bytes"], rb["bytes"]))
        k = int(idx[0])
    else:
        k = None
        step = 1 << 20
        o = 0
        while o < n:
            e = min(o + step, n)
            if mv[ra["data"] + o:ra["data"] + e] != mv[rb["data"] + o:rb["data"] + e]:
                for j in range(o, e):
                    if buf[ra["data"] + j] != buf[rb["data"] + j]:
                        k = j
                        break
                break
            o = e
        if k is None:
            return None if ra["bytes"] == rb["bytes"] else (None, None, n)
    rowbytes = ra["V"] * 4
    return (k // rowbytes, (k % rowbytes) // 4, k)


def record_margins(buf, rec, near=NEAR_TIE_MARGIN):
    """Per-row top-1 margin of one record: (rows, rows_below_near, min margin, its row,
    last-row margin, last-row argmax).

    The margin is logit[top-1] - logit[runner-up], the C9 statistic reused here: a row whose margin
    is below the observed delta band is a predicted flip site (the oracle's G4).
    """
    T, V = rec["T"], rec["V"]
    mv = memoryview(buf)
    if np is not None:
        x = np.frombuffer(mv, dtype="<f4", count=T * V, offset=rec["data"]).reshape(T, V)
        part = np.partition(x, V - 2, axis=1)
        m = (part[:, -1] - part[:, -2]).astype("float64")
        am = x.argmax(axis=1)
        below = int((m < near).sum())
        lo = int(m.argmin())
        return {"rows": T, "below": below, "min": float(m[lo]), "min_row": lo,
                "last_margin": float(m[T - 1]), "last_argmax": int(am[T - 1]),
                "argmax": am}
    below = 0
    lo_m = None
    lo_row = 0
    last_m = 0.0
    last_am = -1
    row = [0.0] * V
    for t in range(T):
        base = rec["data"] + t * V * 4
        for v in range(V):
            row[v] = struct.unpack_from("<f", buf, base + v * 4)[0]
        top = sorted(range(V), key=row.__getitem__, reverse=True)[:2]
        m = row[top[0]] - row[top[1]]
        last_m, last_am = m, top[0]
        if m < near:
            below += 1
        if lo_m is None or m < lo_m:
            lo_m, lo_row = m, t
    return {"rows": T, "below": below, "min": lo_m if lo_m is not None else 0.0,
            "min_row": lo_row, "last_margin": last_m, "last_argmax": last_am, "argmax": None}


def report_logits_dump(path, sends, primary_trace):
    """The dump section: G1 byte equality, G2 first difference, G4 near-tie prediction, G3 check."""
    size = os.path.getsize(path)
    print()
    print("-- logits dump (%s)" % path)
    print("   %d bytes (%.2f GiB); record = {int32 magic 0x%08X, T, n_vocab, record, int64 position}"
          " then T x n_vocab f32 (verify.cpp:3673 at 321023f602)" % (size, size / (1 << 30), LOGITS_MAGIC))
    import mmap
    with open(path, "rb") as f:
        if size == 0:
            print("ABSENT CONTENT: the dump file is empty; the engine did not write a record")
            return
        buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            recs, note = scan_logits_records(buf)
            if note:
                print("   NOTE: %s" % note)
            if not recs:
                print("ABSENT CONTENT: no complete record in the file")
                return
            groups, gnote = send_groups_for_dump(recs, sends)
            if gnote:
                print("   NOTE: %s" % gnote)
            widths = sorted({r["V"] for r in recs})
            print("   %d record(s), %d send group(s); n_vocab %s; T range %d..%d"
                  % (len(recs), len(groups), ",".join(str(v) for v in widths),
                     min(r["T"] for r in recs), max(r["T"] for r in recs)))
            prompt_lines = sum(len(s["prompts"]) for s in sends)
            if len(groups) != len(sends):
                print("   UNCERTAIN: %d dump group(s) vs %d send(s) (%d prompt line(s)); a pos0"
                      " restart inside a send (a wrap-up re-read) splits a send in two. Assigning"
                      " groups to sends in order." % (len(groups), len(sends), prompt_lines))
            if len(widths) > 1:
                print("   NOTE: n_vocab differs between records (%d values); rows cannot be compared"
                      " across those records" % len(widths))

            # per-send summary + G4
            print()
            print("   -- per send: records, rows, G4 rows whose top-1 margin < %.2f (predicted flip"
                  " sites), first such record, smallest margin" % NEAR_TIE_MARGIN)
            print("   %-4s %-24s %6s %7s %7s %-14s %-22s %s" % (
                "send", "label", "recs", "rows", "near<", "first near rec", "smallest margin", "last-row margins (first recs)"))
            margins = {}
            for gi, g in enumerate(groups):
                s = sends[gi] if gi < len(sends) else None
                label = ("s%d %s" % (s["n"], s["label"])) if s is not None else "(unmapped group %d)" % gi
                tot_rows = 0
                tot_below = 0
                first_near = None
                best = None
                lastm = []
                for ri, r in enumerate(g):
                    m = record_margins(buf, r)
                    margins[(gi, ri)] = m
                    tot_rows += m["rows"]
                    tot_below += m["below"]
                    if m["below"] and first_near is None:
                        first_near = "r%d (%d row(s))" % (ri, m["below"])
                    if best is None or m["min"] < best[0]:
                        best = (m["min"], ri, m["min_row"])
                    if ri < 4:
                        lastm.append("r%d T=%d m=%.3f" % (ri, r["T"], m["last_margin"]))
                print("   %-4s %-24s %6d %7d %7d %-14s %-22s %s" % (
                    s["n"] if s is not None else "-", label[:24], len(g), tot_rows, tot_below,
                    first_near or "-",
                    "%.4f (r%d row%d)" % best if best else "-",
                    "; ".join(lastm)))
            print("   (near = rows whose top-1 margin is below the DIV-A1 top-5-restricted delta"
                  " ceiling %.2f; per record the LAST row decides that round's token)" % NEAR_TIE_MARGIN)

            # G1/G2: same-record byte equality across sends
            print()
            print("   -- G1/G2: same-record byte equality across sends (aligned by record index"
                  " within the send; record 0 = the 5-token read)")
            print("   %-14s %6s %6s %-10s %-30s %s" % (
                "pair", "cmp", "equal", "rec0", "first differing (rec,row,col)", "verdict"))
            warm_idx = [i for i, s in enumerate(sends) if not s["cold"] and i < len(groups)]
            pairs_diff_at_0 = 0
            pairs_diff = 0
            pairs = 0
            for x in range(len(warm_idx)):
                for y in range(x + 1, len(warm_idx)):
                    ia, ib = warm_idx[x], warm_idx[y]
                    ga, gb = groups[ia], groups[ib]
                    n = min(len(ga), len(gb))
                    eq = 0
                    first = None
                    for k in range(n):
                        ra, rb = ga[k], gb[k]
                        if ra["V"] != rb["V"]:
                            first = (k, None, None)
                            break
                        if record_digest(buf, ra) == record_digest(buf, rb):
                            eq += 1
                            continue
                        d = first_record_difference(buf, ra, rb)
                        first = (k, d[0] if d else None, d[1] if d else None)
                        break
                    pairs += 1
                    rec0_same = n > 0 and record_digest(buf, ga[0]) == record_digest(buf, gb[0])
                    if not rec0_same:
                        pairs_diff_at_0 += 1
                    if first is not None:
                        pairs_diff += 1
                    print("   %-14s %6d %6d %-10s %-30s %s" % (
                        "s%d vs s%d" % (sends[ia]["n"], sends[ib]["n"]), n, eq,
                        "same" if rec0_same else "DIFFERS",
                        ("r%d row%s col%s" % (first[0], first[1], first[2])) if first else "-",
                        ("first difference at record %d" % first[0]) if first and eq == first[0] else
                        ("identical in all %d record(s)" % n if first is None else "records after %d not compared" % n)))
            if pairs:
                print("   G1 live-ness: %d of %d warm pair(s) differ at record 0; %d of %d differ at"
                      " some record" % (pairs_diff_at_0, pairs, pairs_diff, pairs))
                if pairs_diff_at_0 == 0 and pairs_diff == 0:
                    print("   G1 OUTCOME: no warm pair differs in any record - deterministic under"
                          " per-window sync (report exactly that, and lean on boot 2; do NOT claim"
                          " determinism)")
                elif pairs_diff_at_0 > 0:
                    print("   G1 OUTCOME: the race is live in the dump - record 0 (the 5-token read)"
                          " already differs for %d pair(s)" % pairs_diff_at_0)
                else:
                    print("   G1 OUTCOME: record 0 agrees for every pair but a later record differs;"
                          " the first difference is in the decode windows (see G2)")
            print("   (G1: if EVERY warm pair were byte-identical at every record, the per-window host"
                  " copy and fflush would have suppressed the race - that is 'deterministic under"
                  " per-window sync', never 'deterministic')")

            # G3: dump argmax vs the spec trace's committed ids, best effort
            print()
            print("   -- G3: dump last-row argmax vs the spec trace's committed ids (best effort:"
                  " records are verify windows, trace lines are timed rounds)")
            if not primary_trace:
                print("   (no spec trace blocks; nothing to cross-check)")
            else:
                print("   %-24s %6s %6s %s" % ("send", "cmp", "agree", "first disagreement"))
                for gi, g in enumerate(groups):
                    s = sends[gi] if gi < len(sends) else None
                    if s is None or s["n"] not in primary_trace:
                        continue
                    block = primary_trace[s["n"]]
                    rounds = block["rounds"] if block else []
                    cmp_n = min(len(g), len(rounds))
                    agree = 0
                    first_bad = None
                    for k in range(cmp_n):
                        m = margins.get((gi, k))
                        if m is None:
                            m = record_margins(buf, g[k])
                        ids = rounds[k]
                        if ids and m["last_argmax"] == ids[-1]:
                            agree += 1
                        elif first_bad is None:
                            first_bad = "r%d dump %d vs trace %s" % (k, m["last_argmax"], ids[-1] if ids else "?")
                    print("   %-24s %6d %6d %s" % ("s%d %s" % (s["n"], s["label"])[:24], cmp_n, agree,
                                                   first_bad or "-"))
                print("   (agreement is expected only where the trace's round k is the dump's record k;"
                  " a systematic offset voids G2, not the dump)")

            # G4 follow-up: what the near-tie records say against the first committed-id split
            if primary_trace:
                print()
                print("   -- G4 read: the first committed-id split per send against the near-tie rows")
                print("   %-24s %-16s %s" % ("send", "first split", "last-row margin at that record"))
                ref_n = next(iter(primary_trace))
                ref = primary_trace[ref_n]["rounds"]
                for gi, g in enumerate(groups):
                    s = sends[gi] if gi < len(sends) else None
                    if s is None or s["n"] not in primary_trace:
                        continue
                    rounds = primary_trace[s["n"]]["rounds"]
                    fd = None
                    for r in range(min(len(rounds), len(ref))):
                        if rounds[r] != ref[r]:
                            fd = r
                            break
                    if fd is None:
                        print("   %-24s %-16s %s" % ("s%d %s" % (s["n"], s["label"])[:24], "-",
                                                     "no split over %d round(s)" % len(rounds)))
                        continue
                    m = margins.get((gi, fd)) or (record_margins(buf, g[fd]) if fd < len(g) else None)
                    print("   %-24s %-16s %s" % (
                        "s%d %s" % (s["n"], s["label"])[:24], "round %d" % fd,
                        ("record %d last-row margin %.4f (%s)" % (
                            fd, m["last_margin"],
                            "below" if m["last_margin"] < NEAR_TIE_MARGIN else "above")
                         + " the %.2f ceiling" % NEAR_TIE_MARGIN) if m else "no record %d in the dump" % fd))
        finally:
            buf.close()

# ----------------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Read-only within-boot repeat analyzer: prefill counters, response shas, "
                    "first-logits dumps, spec trace.")
    ap.add_argument("--elog", required=True, help="the engine log the requests were measured in")
    ap.add_argument("--run", action="append", required=True, metavar="DIR",
                    help="a driver record directory (repeat for run1, run2, ...)")
    ap.add_argument("--spec-trace", help="STRATA_SPEC_TRACE file (default: <window>/logs/<KEY>-spectrace.txt, "
                                        "KEY read from the --elog name - never another window's file)")
    ap.add_argument("--first-logits", help="STRATA_DUMP_FIRST_LOGITS base path (default: "
                                           "<window>/logs/<KEY>-firstlogits.txt, KEY read from the --elog name)")
    ap.add_argument("--aux-off", action="store_true",
                    help="the runner injected no aux keys (--aux-dumps off): SKIP the first-logits and "
                         "spec-trace sections and say so, instead of reading whatever file sits at the "
                         "default path (which would be an earlier window's artifacts)")
    ap.add_argument("--baseline-run", action="append", default=[], metavar="DIR",
                    help="a record directory to compare the window's cold send against "
                         "(repeatable; the elog comes from the record unless --baseline-elog)")
    ap.add_argument("--baseline-elog", action="append", default=[], metavar="PATH",
                    help="the engine log for the matching --baseline-run (repeatable, same order)")
    ap.add_argument("--logits-dump", metavar="PATH",
                    help="a STRATA_LOGITS_DUMP file: one record {magic,T,n_vocab,record,position}"
                         " then T x n_vocab f32 per verify window (verify.cpp:3673). Reports per-record"
                         " byte equality across warm sends (G1), the first differing (record,row,col)"
                         " (G2), and the rows whose top-1 margin is below the measured 0.48 delta"
                         " ceiling (G4).")
    a = ap.parse_args(argv)

    if not os.path.isfile(a.elog):
        print("ERROR: no engine log at %s" % a.elog, file=sys.stderr)
        return 2
    if a.baseline_elog and len(a.baseline_elog) != len(a.baseline_run):
        print("ERROR: %d --baseline-run but %d --baseline-elog; give them in matching order"
              % (len(a.baseline_run), len(a.baseline_elog)), file=sys.stderr)
        return 2
    raw = read_elog(a.elog)
    win = os.path.dirname(os.path.dirname(os.path.abspath(a.elog)))
    # THE AUX ARTIFACTS BELONG TO THIS BOOT'S OWN KEY, NEVER A HARDCODED ONE. The engine log is
    # <win>/logs/<KEY>-engine.log, so this boot's trace files are <KEY>-spectrace.txt and
    # <KEY>-firstlogits.txt. Hardcoding DIV-A1 here made an aux-OFF window (no aux flags passed)
    # read the 2026-12-03 window's artifacts and print them as its own comparisons - the stale-aux
    # read in the 2026-12-04 ids window (journal eea0fbfa7c). With --aux-off nothing is read at all.
    _elog_base = os.path.basename(os.path.abspath(a.elog))
    _key = _elog_base[:-len("-engine.log")] if _elog_base.endswith("-engine.log") else _elog_base
    spec_trace = None if a.aux_off else (a.spec_trace or os.path.join(win, "logs", _key + "-spectrace.txt"))
    first_logits = None if a.aux_off else (a.first_logits or os.path.join(win, "logs", _key + "-firstlogits.txt"))

    sends = collect(a.run, raw)

    print("=== within-boot repeat analysis")
    print("elog      %s (%d bytes)" % (a.elog, len(raw)))
    _plain = raw.replace(b"\0", b"").decode("utf-8", "replace")
    _boots = len(BOOT_RE.findall(_plain))
    if _boots > 1:
        print("boots     %d 'engine started' lines: the log SPANS %d BOOTS; prompt lines and"
              " whole-log slices are taken from the LAST boot only (%d of %d lines)"
              % (_boots, _boots, boot_prompt_lines(raw), len(PROMPT_RE.findall(_plain))))
    print("run dirs  %s" % ", ".join(a.run))
    print("requests  %d" % len(sends))
    print("keying    (request, pass, relative chunk, gpu) - C8: the chunk number is boot-wide, so")
    print("          a wrap-up read's counters are request >= 1, never request-0 pass 0")
    if not sends:
        print("NOTE: no driver records found; nothing to compare (did the sends run?)")
        return 0

    print()
    print("-- requests")
    print("%-4s %-24s %-4s %9s %-17s %-18s %-10s %-7s %s" % (
        "send", "label", "kind", "wall_s", "sha16", "elog window", "counters", "retry", "cache"))
    for s in sends:
        p0, lp, wr = counter_counts(s)
        counters = "%d+%d+%dw" % (p0, lp, wr) if s["counters"] else "none"
        cache = ",".join("%s%d" % (k, v) for k, v in sorted(s["cache"].items())) or "-"
        print("%-4d %-24s %-4s %9s %-17s %-18s %-10s %-7s %s" % (
            s["n"], s["label"], "cold" if s["cold"] else "warm",
            s["wall"] if s["wall"] is not None else "NA",
            s["sha"][:16] or "NA",
            "%s..%s" % (s["start"], s["end"]),
            counters, s["retries"] if s["retries"] else "-", cache))
    print("(counters = request-0 pass-0 keys + request-0 later-pass keys + wrap-request keys;")
    print(" retry = 'non-finite logits (#879)' markers in the send's window, i.e. prefill re-runs)")

    print()
    print("-- prompt lines per send (one per engine request; a thinking wrap-up adds one)")
    for s in sends:
        if not s["prompts"]:
            print("%-4d (no prompt line in the window)" % s["n"])
            continue
        for j, p in enumerate(s["prompts"]):
            print("%-4d %-24s %s total=%d reused=%d read=%d generated=%s" % (
                s["n"], s["label"], "prompt" if j == 0 else "wrap  ",
                p["total"], p["reused"], p["read"], p["generated"]))

    print()
    print("-- prefill counter comparison, THE PASS THAT PRODUCED THE REPLY (primary detector;")
    print("   normally request 0 pass 0; for a RETRIED send its LAST pass, never the failed one;")
    print("   key = chunk, gpu)")
    print("%-28s %5s %9s %-24s %s" % ("pair", "keys", "differing", "first differing", "detail"))
    for i in range(len(sends)):
        for j in range(i + 1, len(sends)):
            sa, sb = sends[i], sends[j]
            compare_counters("s%d vs s%d" % (sa["n"], sb["n"]),
                             reply_counters(sa), reply_counters(sb),
                             sa["label"], sb["label"])

    print()
    print("-- request-0 later passes (wrap-up re-reads; compared only where BOTH sends have the pass)")
    any_later = False
    for i in range(len(sends)):
        for j in range(i + 1, len(sends)):
            sa, sb = sends[i], sends[j]
            la, lb = later_passes(sa["counters"]), later_passes(sb["counters"])
            for p in sorted(set(la) & set(lb)):
                any_later = True
                compare_counters("s%d vs s%d pass %d" % (sa["n"], sb["n"], p),
                                 la[p], lb[p], sa["label"], sb["label"])
    if not any_later:
        print("(no pass >= 1 in two sends of this window; nothing to compare here)")

    print()
    print("-- wrap-up request counters (request >= 1; a different prompt, reported, never pass 0)")
    any_wrap = False
    for i in range(len(sends)):
        for j in range(i + 1, len(sends)):
            sa, sb = sends[i], sends[j]
            wa, wb = wrap_requests(sa["counters"]), wrap_requests(sb["counters"])
            for req in sorted(set(wa) & set(wb)):
                for p in sorted(set(wa[req]) & set(wb[req])):
                    any_wrap = True
                    ta = sa["prompts"][req]["total"] if req < len(sa["prompts"]) else "?"
                    tb = sb["prompts"][req]["total"] if req < len(sb["prompts"]) else "?"
                    label = "s%d vs s%d req%d pass %d" % (sa["n"], sb["n"], req, p)
                    print("  (request %d prompt total: s%d %s tokens, s%d %s tokens)"
                          % (req, sa["n"], ta, sb["n"], tb))
                    compare_counters(label, wa[req][p], wb[req][p],
                                     sa["label"], sb["label"])
    if not any_wrap:
        print("(no wrap-up request printed counters in two sends of this window; nothing to compare)")

    cold = next((s for s in sends if s["cold"]), None)
    if a.baseline_run:
        print()
        print("-- cold send vs baselines (cold-vs-cold, same arm/pin/prompt; REQUEST 0 PASS 0 only)")
        if cold is None:
            print("(the window has no cold send; nothing to compare against a baseline)")
        else:
            print("window cold send: s%d %s sha %s" % (cold["n"], cold["label"], cold["sha"][:16]))
            print("%-28s %5s %9s %-24s %s" % ("baseline", "keys", "differing", "first differing", "detail"))
            for bi, bdir in enumerate(a.baseline_run):
                belog = a.baseline_elog[bi] if a.baseline_elog else None
                recs = load_records(bdir)
                if not recs:
                    print("%-28s %s" % (os.path.basename(bdir), "no driver record in that directory"))
                    continue
                for path, rec in recs:
                    elog = belog or rec.get("elog")
                    label = "%s/%s" % (os.path.basename(bdir.rstrip("/")), rec.get("arm"))
                    if not elog or not os.path.isfile(elog):
                        print("%-28s no engine log (%s)" % (label, elog))
                        continue
                    braw = read_elog(elog)
                    q = (rec.get("requests") or [{}])[0]
                    seg = window(braw, q.get("elog_start"), q.get("elog_end"))
                    bmap = primary(parse_counters(seg))
                    print("  (baseline %s: sha %s, elog %s)" % (
                        label, (q.get("response_sha256") or "NA")[:16], os.path.basename(elog)))
                    compare_counters(label, reply_counters(cold), bmap,
                                     cold["label"], label)

    print()
    print("-- response shas")
    groups: dict = {}
    for s in sends:
        groups.setdefault(s["sha"], []).append(s)
    for sha, members in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        print("%-17s %2d  %s" % (sha[:16] or "NA", len(members),
                                 ", ".join("s%d (%s)" % (m["n"], m["label"]) for m in members)))
    if len(groups) == 1:
        print("verdict: %d sends -> 1 distinct reply: IDENTICAL" % len(sends))
    else:
        print("verdict: %d sends -> %d distinct replies: DIVERGENT" % (len(sends), len(groups)))

    # --- retry count (the RACEIDS2 pass signal) ------------------------------------------
    # A retry means a prefill produced NON-FINITE LOGITS - the race firing. It is a FAILURE of the
    # window ON ITS OWN: 8/8 identical shas with one retry is not a pass (oracle ruling 2026-12-04,
    # journal f7bd18d66f). The per-send pass that produced the reply is the LAST pass.
    print()
    print("-- retry count (a retry = a prefill produced non-finite logits: the race fired)")
    retry_sends = [s for s in sends if s["retries"]]
    total_retries = sum(s["retries"] for s in sends)
    print("RETRY COUNT %d (%d send(s) retried: %s)" % (
        total_retries, len(retry_sends),
        ", ".join("s%d" % s["n"] for s in retry_sends) if retry_sends else "none"))
    for s in retry_sends:
        print("  s%d %s: %d retry pass(es); the reply sha %s came from the LAST pass (pass %d of"
              " %d prompt line(s)), not from the FAILED first pass"
              % (s["n"], s["label"], s["retries"], s["sha"][:16] or "NA",
                 s["reply_pass"], len(s["prompts"])))
        # a retry re-reads the SAME prompt; a thinking wrap-up read is a DIFFERENT (longer) one
        if len(s["prompts"]) >= 2 and s["prompts"][0]["total"] == s["prompts"][-1]["total"]:
            print("       (its request 1 re-reads the same %d-token prompt: a RETRY, not a"
                  " thinking wrap-up read)" % s["prompts"][0]["total"])
    # A DECODE non-finite is a window FAIL that is NOT a retry (oracle follow-up D2): nonfinite_hit
    # is also called from the decode paths (generate.cpp:22111, :22676), and a decode non-finite has
    # no re-prefill behind it. Printed ALWAYS so the two causes can never be confused: the FAIL
    # direction is unchanged, but the recorded cause must be true.
    total_decode_nf = sum(s["decode_nf"] for s in sends)
    decode_nf_sends = [s for s in sends if s["decode_nf"]]
    print("DECODE NON-FINITE %d (not a retry; the window still fails)" % total_decode_nf)
    for s in decode_nf_sends:
        print("  s%d %s: %d non-finite decode window(s)"
              % (s["n"], s["label"], s["decode_nf"]))
        # A decode non-finite is not ITSELF a retry, but the engine may still re-prefill after it.
        # Saying "no retry pass" here would be false for exactly the window that has both: record
        # what the send's prompt lines show instead of asserting the absence.
        if len(s["prompts"]) >= 2:
            print("       a re-prefill FOLLOWED it (%d prompt lines, same %d-token prompt): the"
                  " dump counts that as the retry pass, but its recorded trigger is a DECODE"
                  " non-finite, not a prompt-window one"
                  % (len(s["prompts"]), s["prompts"][0]["total"]))
        else:
            print("       no re-prefill followed it in this send: a window FAIL with NO retry pass")
    # CAUSE and PASS are different questions and must never be merged silently: the parser counts a
    # positional trailing GROUP (a re-prefill, whatever triggered it), while the two counts above
    # name the CAUSE. A decode non-finite followed by a re-prefill is therefore RETRY COUNT 0 here
    # and still a trailing retry group there - by design, not a disagreement about the window.
    if total_decode_nf and any(len(s["prompts"]) >= 2 for s in decode_nf_sends):
        print("  (the parser's positional retry group counts RE-PREFILLS: this window still shows"
              " one there. Cause != pass - the window FAILS either way.)")
    # EVERY (#879) LINE MUST BE ACCOUNTED FOR (oracle follow-up D2 residual). The two counts above
    # cover only the SERVE window emitters. A BATCH non-finite ("in slot N at position") and the
    # opt-in TAIL RETRY ("tail retry: N tokens from") match NEITHER pattern, so without this check
    # a batch window or a --prompt-window-retry arm would print "PASS SIGNAL: no retry" over a
    # real non-finite failure - the pass line would not be durable. ANY unaccounted line takes the
    # FAIL branch.
    #
    # LINES MINUS FOLLOW-ONS, never a whitelist of event shapes: one event prints THREE "(#879)"
    # lines (detection, "context:", "after non-finite logits"), so a raw ANY_NF_RE count reads 3
    # for RACEIDS1W's single event. Subtracting the KNOWN follow-on lines leaves exactly the
    # detection lines, and anything left over is an event no pattern claimed. This is deliberately
    # fail-CLOSED: an emitter shape nobody enumerated lands here and FAILS the window, where a
    # whitelist of known shapes would match neither and quietly compute 0 - 0 = 0.
    # The scan is the WHOLE elog, so an event outside every send window still fails the window.
    nf_lines = len(ANY_NF_RE.findall(_plain))
    nf_followons = len(NF_FOLLOWON_RE.findall(_plain))
    nf_detections = nf_lines - nf_followons
    unclassified_nf = nf_detections - (total_retries + total_decode_nf)
    if unclassified_nf != 0:
        print("UNCLASSIFIED NON-FINITE %d (a batch non-finite or a tail retry: matched neither the"
              " prompt-window nor the decode pattern, so no cause was recorded; the window FAILS)"
              % unclassified_nf)
    if retry_sends or decode_nf_sends or unclassified_nf != 0:
        print("PASS SIGNAL: FAIL - %d prompt-window retry pass(es) + %d decode non-finite(s) + %d"
              " unclassified non-finite(s) in this window (any of them fails the window, whatever"
              " the shas say)"
              % (total_retries, total_decode_nf, unclassified_nf))
    else:
        print("PASS SIGNAL: no retry in this window (a retry would mean a prefill produced"
              " non-finite logits)")

    warm = [s for s in sends if not s["cold"]]
    if len(warm) >= 2:
        wg: dict = {}
        for s in warm:
            wg.setdefault(s["sha"], []).append(s)
        if len(wg) == 1:
            print("warm sends: %d -> 1 distinct reply: warm-to-warm IDENTICAL" % len(warm))
        else:
            print("warm sends: %d -> %d distinct replies: warm-to-warm DIVERGENT" % (len(warm), len(wg)))
    elif len(warm) == 1:
        print("warm sends: 1 (single warm send; no warm-to-warm comparison in this set)")

    # --- first logits -------------------------------------------------------------------
    print()
    if a.aux_off:
        print("-- first-logits dumps SKIPPED: --aux-off, this boot injected no STRATA_DUMP_FIRST_LOGITS")
        print("   (no file is read; a file left at a default path would be an earlier window's)")
        first_logits = None
    else:
        print("-- first-logits dumps (%s.<n>, one per first window)" % first_logits)
    dumps = find_dumps(first_logits) if first_logits else []
    if a.aux_off:
        pass                      # the SKIPPED line above already said why; no ABSENT line
    elif not dumps:
        print("ABSENT: no %s.<n> file. Either the dump was not enabled for this boot, or the "
              "engine could not write it (see the elog for 'cannot write')." % first_logits)
    else:
        assign, note = map_dumps(dumps, sends)
        print("mapping: %s" % note)
        vectors = {}
        meta = {}
        for s, role, idx, path in assign:
            vec = load_floats(path)
            vectors[idx] = vec
            meta[idx] = (s, role)
            who = ("s%d %s" % (s["n"], s["label"])) if s is not None else "(unmapped)"
            print("  .%-3s %-6s %-30s %9d bytes  %6d floats  sha %s" % (
                idx, role, who, os.path.getsize(path), len(vec),
                hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]))
        print()
        print("%-12s %-10s %-4s %11s %11s %-9s %-5s %8s %8s %8s %9s %s" % (
            "pair", "kind", "eq", "max|delta|", "top5|d|", "argmax", "top5",
            "marginA", "marginB", "marginD", "d@argmax", "verdict"))
        idxs = [i for i, _ in sorted(vectors.items())]
        for x in range(len(idxs)):
            for y in range(x + 1, len(idxs)):
                ia, ib = idxs[x], idxs[y]
                va, vb = vectors[ia], vectors[ib]
                sa_, rola = meta[ia]
                sb_, rolb = meta[ib]
                if "wrap" in (rola, rolb):
                    kind = "wrap"
                elif sa_ is not None and sb_ is not None:
                    if sa_["cold"] and sb_["cold"]:
                        kind = "cold-cold"
                    elif sa_["cold"] or sb_["cold"]:
                        kind = "cold-warm"
                    else:
                        kind = "warm-warm"
                else:
                    kind = "?"
                st = logit_stats(va, vb)
                print("%-12s %-10s %-4s %11.6g %11.6g %-9s %-5s %8.4f %8.4f %+8.4f %9s %s" % (
                    ".%d vs .%d" % (ia, ib), kind, "yes" if va == vb else "no",
                    st["maxd"], st["top5_maxd"],
                    "same (%d)" % st["am_a"] if st["am_a"] == st["am_b"]
                    else "%d vs %d" % (st["am_a"], st["am_b"]),
                    "%d/%d" % (st["overlap"], st["k"]),
                    st["margin_a"], st["margin_b"], st["margin_a"] - st["margin_b"],
                    "NA" if st["delta_am"] is None else "%+.4f" % st["delta_am"],
                    st["verdict"]))
        print("(top5|d| = max|delta| restricted to the top-5 of either vector; margin = top-1 logit")
        print(" minus runner-up per dump; marginD = marginA - marginB; d@argmax = delta at A's")
        print(" argmax. margin>delta means the surviving argmax could not have flipped.)")
        print("(the first window's forward pass is not bit-for-bit reproducible; the dump is taken")
        print(" after every MoE layer, so it cannot place the noise before or at the router)")

    # --- spec trace ---------------------------------------------------------------------
    prim = {}      # send n -> its first trace block (the committed-id reference for G3)
    print()
    if a.aux_off:
        print("-- spec trace SKIPPED: --aux-off, this boot injected no STRATA_SPEC_TRACE")
        print("   (no file is read; a file left at a default path would be an earlier window's)")
    elif not os.path.isfile(spec_trace):
        print("-- spec trace (%s)" % spec_trace)
        print("ABSENT: no %s. Either the trace was not enabled for this boot, or nothing timed ran."
              % spec_trace)
    else:
        print("-- spec trace (%s)" % spec_trace)
        blocks = parse_trace(spec_trace)
        print("%d bytes, %d request block(s)" % (os.path.getsize(spec_trace), len(blocks)))
        assign, note = map_blocks(blocks, sends)
        if note:
            print("mapping: %s" % note)
        for s, got in assign:
            if not got:
                continue
            if s is not None:
                prim[s["n"]] = got[0]
            print("  %-24s %d block(s): %s" % (
                ("s%d %s" % (s["n"], s["label"])) if s else "(unmapped)",
                len(got),
                "; ".join("prompt %d df2 %d spec %d rounds %d" % (
                    b["prompt"], b["df2"], b["spec"], len(b["rounds"])) for b in got)))
        first = next((s for s in sends if s["n"] in prim), None)
        if first is not None and prim[first["n"]]["rounds"]:
            ref = prim[first["n"]]["rounds"]
            print()
            print("reference: s%d first round commits %s" % (first["n"], ref[0][:12]))
            print("%-24s %6s %-14s %s" % ("send", "rounds", "first diff", "ids at that round"))
            for s in sends:
                b = prim.get(s["n"])
                if b is None:
                    print("%-24s %6s %-14s %s" % (s["label"], "-", "-", "no trace block"))
                    continue
                rounds = b["rounds"]
                fd = None
                for r in range(min(len(rounds), len(ref))):
                    if rounds[r] != ref[r]:
                        fd = r
                        break
                if fd is None and len(rounds) != len(ref):
                    fd = min(len(rounds), len(ref))
                if fd is None:
                    print("%-24s %6d %-14s %s" % (s["label"], len(rounds), "-",
                                                  "same as s%d in all %d rounds" % (first["n"], len(rounds))))
                else:
                    ids = rounds[fd] if fd < len(rounds) else None
                    print("%-24s %6d %-14s %s" % (
                        s["label"], len(rounds), "round %d" % fd,
                        ("%s (ref %s)" % (ids[:12], ref[fd][:12])) if ids is not None else "ref ran longer"))
        print("(rounds are traced from the second window on; the FIRST generated token is only in "
              "the logits dump)")

    # --- logits dump (STRATA_LOGITS_DUMP; G1/G2/G3/G4) -----------------------------------
    if a.logits_dump:
        if not os.path.isfile(a.logits_dump):
            print()
            print("-- logits dump (%s)" % a.logits_dump)
            print("ABSENT: no such file. Either STRATA_LOGITS_DUMP was not set for this boot, or the"
                  " engine could not open it (see the elog for 'STRATA_LOGITS_DUMP copy failed').")
        else:
            report_logits_dump(a.logits_dump, sends, prim)

    print()
    print("-- notes")
    print("cold sends with request-0 pass-0 counters: %d of %d; warm sends without: %d of %d" % (
        len([s for s in sends if s["cold"] and primary(s["counters"])]),
        len([s for s in sends if s["cold"]]),
        len([s for s in sends if not s["cold"] and not primary(s["counters"])]),
        len([s for s in sends if not s["cold"]])))
    if any(not s["cold"] and not primary(s["counters"]) for s in sends):
        print("warm requests print no per-chunk prefill counters on this pin (conversation-cache")
        print("resume); the counter detector is defined on cold requests, the shas cover the warm ones.")
    print("C8: a wrap-up read > --short-read (64) prints counters in request >= 1; those keys are")
    print("reported in the wrap section only and never counted against a cold send's pass 0.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
