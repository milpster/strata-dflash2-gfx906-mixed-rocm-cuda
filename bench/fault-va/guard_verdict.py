#!/usr/bin/env python3
"""guard_verdict.py - whose pointer was it? One verdict per kernel fault, from a guarded engine log.

WHAT IT ANSWERS.  The diagnostic engine (commit a88212a72a, src/core/ptr_guard.cpp) prints every
pool-range pointer it sees on a device path:

    strata ptr-guard: HOST POINTER IN DEVICE PATH: where=%s ptr=%p offset=%llu pool_base=%p pool_bytes=%llu detail=%s
    strata ptr-guard: expected seam where=%s capped at %u lines (a known host handoff); further hits are counted, not printed
    strata ptr-guard: aborting (STRATA_PTR_GUARD_ABORT=1)

and the kernel reports a fault as

    Memory access fault by GPU node-<n> (Agent handle: <hex>) on address 0x<hex>. Reason: Page not present or supervisor privilege.

THE DECISION (Oracle's criterion, applied verbatim, never relaxed):

  TRUE HIT     some guard line's ptr EQUALS the fault address (compared as integers).  That line's
               where=/offset=/detail= names the call site that handed the GPU a host pointer.
               Exit 3.
               An EXPECTED seam (a known host handoff) NEVER scores TRUE HIT, however exactly
               its ptr and offset match: those call sites are the engine's own intended handoffs,
               so a fault whose address equals one is still NEGATIVE, with the matching expected
               seam printed in the explanation for the reader.  Expected seams are never filtered
               out silently: every distinct where= is listed with its hit count and marked.
  NEGATIVE     a fault exists, no guard line's ptr equals it: no host pointer escaped, so the fault
               is a device-VA collision or a userptr problem, NOT the pool host pointer.  On gfx906
               device VAs live in the process address space, so a legitimate VRAM address can fall
               inside the pool's host range; that is what a negative looks like.  Exit 4.
  NO FAULT     the run completed without a fault.  Exit 0, and only when arming is proven: a run
               that was never armed must never be reported as a clean result.
  GUARD ABSENT no usable 'strata ptr-guard:' evidence, or none for this fault's own boot: the
               instrument was not armed, so the run proves nothing about the pointer path.  Exit 5.

RULES THIS FILE KEEPS, because the window it is spent on cannot be repeated:

  * NUL-safe: the log is read as BYTES and every NUL is stripped before parsing.  One NUL anywhere
    makes grep call the file binary and print no lines at all.
  * Addresses are normalised through int(): 0x7f4ca2dc0000 == 0x7F4CA2DC0000 == 140725922103296,
    hex and decimal alike.  Both forms are printed in the verdict.
  * Every fault gets its OWN verdict.  A log appended across boots holds several, and one fault's
    answer never stands in for another's.  When the answers differ, a TRUE HIT sets the exit code
    (3): one call site leaking is not cancelled by another segment being GUARD ABSENT, and a
    GUARD ABSENT does not weaken a true hit elsewhere.
  * Boots are split on 'engine started:' (serve/server.py prints it once per engine start) and on
    the older 'file tier (experts.bin)' delimiter; each fault and guard line is attributed to its
    own segment.  A fault is judged only on its own segment's guard lines, and only on guard lines
    that come BEFORE it (a pointer printed later cannot have caused an earlier fault).
  * With no marker at all, the boot boundary is unknown.  If such a file holds faults or guard
    lines the analysis REFUSES (SEGMENTATION FAILED, exit 2) rather than merge boots.
  * Expected-seam wheres are listed, counted and marked, never dropped:
        pool_adapter:*      pool_store:acquire      expert_source:fetch.src
        generate:pin_blobs.register
  * Anything that looks like a guard line but does not parse is reported as UNPARSED with its raw
    text.  A fault line with no address, or a bare 'GPU reset', is CRASH/UNDECIDABLE - never NO
    FAULT, because the run did not complete.
  * A '... capped at N lines' notice means later hits at that where were counted by the engine but
    NOT printed, so that where's count is a lower bound and a negative is caveated.

EXIT CODES: 0 no fault, 3 true hit, 4 negative, 5 instrument not armed, 2 usage/unreadable or
analysis refused (segmentation failed, or a fault with no address).

USAGE:
    guard_verdict.py LOG [--runner-log RUNNER_LOG ...] [--json PATH|-]

  --runner-log   the diag runner's OWN output (diag_boot.sh's stdout/stderr - not the port_ab_boot
                 child log).  It carries the arming proof
                 '[...] guard arrived: STRATA_PTR_GUARD=1 (read from /proc/<pid>/environ)'.
                 Optional, but without proof of arming a log with no guard line is INSTRUMENT NOT
                 ARMED, not a negative.

No boots, no GPU, no engine source, no build: this reads files and prints a verdict.
"""
from __future__ import annotations

import argparse
import bisect
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA = "fault-va/guard-verdict@1"

PG = "strata ptr-guard:"
HOST_MARK = "HOST POINTER IN DEVICE PATH"
ABORT_MARK = "aborting (STRATA_PTR_GUARD_ABORT=1)"
FAULT_MARK = "Memory access fault"
RESET_MARK = "GPU reset"                    # a fault event with no address the kernel printed
ENGINE_STARTED = "engine started:"          # one per engine start (serve/server.py)
DELIM = "file tier (experts.bin)"           # printed once per engine start; the older marker

EXPECTED_EXACT = ("pool_store:acquire", "expert_source:fetch.src", "generate:pin_blobs.register")
EXPECTED_PREFIX = ("pool_adapter:",)

HEX = "0123456789abcdefABCDEF"

EXIT_OK, EXIT_USAGE, EXIT_TRUE_HIT, EXIT_NEGATIVE, EXIT_NOT_ARMED = 0, 2, 3, 4, 5

FAULT_RE = re.compile(
    r"Memory access fault by GPU node-(?P<node>\d+)\s*"
    r"\(Agent handle:\s*(?P<agent>[^)]*)\)"
    r"(?:\s+on address\s+(?P<addr>[^\s.]+)\s*\.?)?")
CAP_RE = re.compile(r"strata ptr-guard: expected seam where=(?P<where>.*?) capped at (?P<cap>\d+) lines")

FIELDS = ("where", "ptr", "offset", "pool_base", "pool_bytes", "detail")


# ---------------------------------------------------------------------------------------- addresses
def parse_addr(tok):
    """An address field as an int.  0x/0X hex in any case, plain decimal, or nothing."""
    if tok is None:
        return None
    t = tok.strip().strip(",").strip()
    if not t or t in ("(nil)", "null"):
        return None
    if len(t) > 2 and t[:2].lower() == "0x":
        body = t[2:].replace("_", "")
        if body and all(c in HEX for c in body):
            return int(body, 16)
        return None
    if t.isdigit():
        return int(t, 10)
    return None


def fmt_addr(a):
    """Both forms, always: hex and the decimal the machine compares on."""
    return "unparsed" if a is None else "0x%x (%d)" % (a, a)


def is_expected(where):
    return bool(where) and (where in EXPECTED_EXACT or where.startswith(EXPECTED_PREFIX))


def expected_reason(where):
    if where in EXPECTED_EXACT:
        return "exact"
    if where and where.startswith(EXPECTED_PREFIX):
        return "prefix " + where.split(":", 1)[0] + ":*"
    return None


# ------------------------------------------------------------------------------------------- reading
def read_log(path):
    """(text, nul_count, byte_len).  Bytes first: a NUL run would make the file look binary."""
    raw = Path(path).read_bytes()
    return (raw.replace(b"\x00", b"").decode("utf-8", "replace"), raw.count(b"\x00"), len(raw))


# ------------------------------------------------------------------------------------------- records
@dataclass
class Hit:
    """One 'HOST POINTER IN DEVICE PATH' line, parsed and self-checked."""
    line: int
    segment: int
    where: str
    ptr: int
    ptr_raw: str
    offset: int
    base: int
    pool_bytes: int
    detail: str

    @property
    def offset_addr(self):
        return self.base + self.offset

    @property
    def in_range(self):
        """ptr inside the printed [pool_base, pool_base + pool_bytes)?

        A real test: the guard prints the range it holds, so a truncated or corrupted line fails it.
        An "offset reconciles" test alone would be vacuous, because ptr_guard.cpp computes
        offset = ptr - pool_base - it can never disagree unless the fields are corrupt.
        """
        return self.base <= self.ptr < self.base + self.pool_bytes

    def inconsistency(self):
        """None when the line agrees with itself, else a sentence saying how it does not."""
        if not self.in_range:
            return ("ptr %s lies outside the printed pool range [0x%x, 0x%x)"
                    % (fmt_addr(self.ptr), self.base, self.base + self.pool_bytes))
        if self.offset_addr != self.ptr:
            return ("pool_base+offset is %s but the printed ptr is %s"
                    % (fmt_addr(self.offset_addr), fmt_addr(self.ptr)))
        return None

    def brief(self):
        return {"line": self.line, "segment": self.segment, "where": self.where,
                "ptr_hex": "0x%x" % self.ptr, "ptr_dec": self.ptr, "ptr_text": fmt_addr(self.ptr),
                "offset": self.offset, "pool_base": "0x%x" % self.base,
                "pool_bytes": self.pool_bytes, "detail": self.detail,
                "expected_seam": is_expected(self.where),
                "expected_because": expected_reason(self.where)}


@dataclass
class Fault:
    line: int
    segment: int
    node: int | None
    agent: str
    addr: int | None
    raw: str
    kind: str = "access"           # "access" (Memory access fault) or "reset" (GPU reset)
    verdict: str = "PENDING"
    why: str = ""
    matches: list = field(default_factory=list)
    ambiguous: list = field(default_factory=list)
    notes: list = field(default_factory=list)


def parse_guard_fields(line):
    """The six where=/ptr=/... fields of a host-pointer line, or None when not all are present."""
    pos, start = [], 0
    for name in FIELDS:
        i = line.find(name + "=", start)
        if i < 0:
            return None
        pos.append((name, i))
        start = i + len(name) + 1
    out = {}
    for n, (name, i) in enumerate(pos):
        vstart = i + len(name) + 1
        vend = pos[n + 1][1] if n + 1 < len(pos) else len(line)
        out[name] = line[vstart:vend].strip()
    return out


# -------------------------------------------------------------------------------------------- arming
ARMED, NOT_ARMED, UNKNOWN = "armed", "not-armed", "unknown"


def scan_arming(sources):
    """What the log and the runner say about STRATA_PTR_GUARD arming.

    Returns (state, evidence, strong_armed) where strong = a line that also shows the evidence is a
    read of the live process (/proc/<pid>/environ), the only proof diag_boot.sh trusts.
    """
    evidence, state, strong_armed = [], UNKNOWN, 0
    for name, body in sources:
        for n, line in enumerate(body.splitlines(), 1):
            if "STRATA_PTR_GUARD" not in line:
                continue
            if "STRATA_PTR_GUARD_ABORT" in line or PG in line:
                continue      # the guard's own output proves the guard RAN; it is not an arming probe
            low = line.lower()
            strong = ("guard arrived" in low or "strata_ptr_guard present" in low
                      or ("/proc/" in line and "environ" in low))
            if "is absent" in low or "absent (" in low or "is present but '0'" in low \
                    or 'is present but "0"' in low:
                this = NOT_ARMED
            elif re.search(r"STRATA_PTR_GUARD=(?!0\b|0['\"\s]|$)[^\s'\"]+", line) \
                    or re.search(r"STRATA_PTR_GUARD present: (?!0\b)[^\s]+", line):
                this = ARMED
            elif re.search(r"STRATA_PTR_GUARD=(0|off|false|no)\b", line, re.I):
                this = NOT_ARMED
            else:
                evidence.append({"source": name, "line": n, "text": line.strip(),
                                 "kind": "unclassified"})
                continue
            kind = ("strong-" if strong else "weak-") + this
            evidence.append({"source": name, "line": n, "text": line.strip(), "kind": kind})
            if strong and this == ARMED:
                strong_armed += 1
            if strong:
                if state != ARMED:
                    state = this
            elif state == UNKNOWN:
                state = this
    return state, evidence, strong_armed


# -------------------------------------------------------------------------------------------- verdict
def judge(fault, hits, arming_state, segment_caps=0, log_has_guard=False):
    """One fault's own verdict, from its own segment's guard lines, in line order.

    Never consults another fault and never another segment: a shared appended log must not lend one
    boot's hit - or one boot's arming proof - to another boot's fault.
    """
    if fault.addr is None:
        if fault.kind == "reset":
            fault.verdict = "CRASH (NO ADDRESS)"
            fault.why = ("a GPU reset with no 'Memory access fault ... on address' line: the run "
                         "crashed without printing an address, so no guard pointer can be compared "
                         "to it. This is NOT a clean result")
        else:
            fault.verdict = "UNDECIDABLE"
            fault.why = ("the fault line prints no address, so no guard pointer can be compared to "
                         "it; this is neither a true hit nor a clean negative")
        return

    true_hits, ambiguous, expected_matches = [], [], []
    for h in hits:
        if h.line >= fault.line:
            fault.notes.append("guard line %d comes AFTER this fault, so it cannot have caused it"
                               % h.line)
            continue
        named = h.ptr == fault.addr
        by_offset = h.offset_addr == fault.addr
        if not (named or by_offset):
            continue
        exp = is_expected(h.where)
        bad = h.inconsistency()
        if named and not exp:
            if bad is None:
                true_hits.append({"hit": h, "reason":
                                  "ptr equality at an unexpected seam; the line's own range and "
                                  "offset agree with the ptr"})
            else:
                ambiguous.append({"hit": h, "reason":
                                  "ptr equals the fault address but the line is INTERNALLY "
                                  "INCONSISTENT: " + bad})
        elif named and exp:
            # Oracle: a known host handoff is NEVER the culprit, however exactly it matches.  The
            # line is reported prominently in the NEGATIVE explanation so the reader sees why a
            # pointer that equals the fault address still does not name a leak.
            expected_matches.append({"hit": h, "reason":
                                     "EXPECTED SEAM (%s): ptr equals the fault address%s, but an "
                                     "expected seam never scores a TRUE HIT"
                                     % (expected_reason(h.where),
                                        " and pool_base+offset reconciles"
                                        if bad is None else " though " + bad)})
        elif named:
            ambiguous.append({"hit": h, "reason":
                              "ptr equals the fault address but the line is INTERNALLY "
                              "INCONSISTENT: %s" % bad})
        else:
            ambiguous.append({"hit": h, "reason":
                              "pool_base+offset is the fault address but the printed ptr (%s) is "
                              "not; the two fields disagree" % fmt_addr(h.ptr)})

    true_hits.sort(key=lambda m: m["hit"].line)
    fault.matches, fault.ambiguous = true_hits, ambiguous + expected_matches

    if true_hits:
        fault.verdict = "TRUE HIT"
        first = true_hits[0]["hit"]
        fault.why = ("guard line %d (where=%s, offset=%d, detail=%s) carries ptr=%s, the fault "
                     "address; that call site handed the GPU a pool host pointer"
                     % (first.line, first.where, first.offset, first.detail, fmt_addr(first.ptr)))
        return

    if not hits and arming_state != ARMED:
        # Arming is PER SEGMENT.  A boot that printed no guard evidence of its own cannot support
        # a "negative" about the pointer path, even if another boot (or one un-attributable /proc
        # proof) shows the guard was armed somewhere in this log.
        fault.verdict = "GUARD ABSENT"
        fault.why = ("no 'strata ptr-guard:' line was printed in this fault's own boot and this "
                     "boot is not shown armed (%s): a boot without guard evidence cannot yield a "
                     "negative about the pointer path - it proves nothing about it. Arming is "
                     "judged per segment; evidence from another boot is not lent across"
                     % ("arming is not-armed" if arming_state == NOT_ARMED else
                        "the /proc proof names one process and this log spans several boots"))
        return

    fault.verdict = "NEGATIVE"
    fault.why = ("%s's ptr equals %s: no host pointer escaped, so this is a device-VA "
                 "collision or a userptr problem, not the pool host pointer (on gfx906 legitimate "
                 "VRAM addresses live in the process address space and can fall inside the pool "
                 "range by accident)"
                 % ("no unexpected-seam guard line" if expected_matches else "no guard line",
                    fmt_addr(fault.addr)))
    if not hits:
        fault.why += (". No full guard line was printed in this boot (only cap notices, if any), so "
                      "the guard had no hit to compare")
        if arming_state != ARMED:
            fault.why += (". THIS BOOT IS NOT SHOWN ARMED: the runner's /proc proof names one live "
                          "process, and in a multi-boot log it cannot be attributed to this boot. "
                          "If this boot was unarmed the negative is vacuous - it is flagged here "
                          "rather than promoted to GUARD ABSENT for the whole log, which does "
                          "contain guard lines")
    for m in expected_matches:
        h = m["hit"]
        fault.why += (". The matching pointer is at the EXPECTED seam where=%s (line %d, offset=%d, "
                      "detail=%s): ptr=%s equals the fault address, but %s is a known host handoff "
                      "and by oracle's criterion an expected seam never scores a TRUE HIT - which "
                      "is exactly why this fault is NEGATIVE and not a leak"
                      % (h.where, h.line, h.offset, h.detail, fmt_addr(h.ptr), h.where))
    if ambiguous:
        fault.why += (". %d guard line(s) matched only partially and are AMBIGUOUS: listed with the "
                      "fault, counted for nothing" % len(ambiguous))
    if segment_caps:
        fault.why += (". CAVEAT: %d cap notice(s) in this boot mean later hits at those wheres were "
                      "counted by the engine but NOT printed, so equality with such a handoff "
                      "cannot be excluded from the log alone" % segment_caps)


def _fault(line, n, marks, faults):
    m = FAULT_RE.search(line)
    if m:
        tok = m.group("addr")
        faults.append(Fault(line=n, segment=segment_of(n, marks), node=int(m.group("node")),
                            agent=m.group("agent").strip(), addr=parse_addr(tok), raw=line.strip()))
        return
    faults.append(Fault(line=n, segment=segment_of(n, marks), node=None, agent="?", addr=None,
                        raw=line.strip(), kind="reset"))


# ---------------------------------------------------------------------------------------- segmentation
def segment_of(line_no, marks):
    """0-based boot index for a line.

    A marker at line n begins the boot that includes line n, so the file head before the FIRST
    marker still belongs to boot 1 (it is that boot's own preamble).
    """
    return max(0, bisect.bisect_right(marks, line_no) - 1)


def segment_table(marks, hits, caps, faults, n_lines):
    if not marks:
        return [{"segment": 0,
                 "label": "whole file (NO boot marker: cannot be split)",
                 "boots_declared": 0, "lines": [1, n_lines],
                 "guard_hits": len(hits), "cap_notices": len(caps), "faults": len(faults)}]
    starts = [1] + marks[1:]
    ends = [m - 1 for m in marks[1:]] + [n_lines]
    return [{"segment": k, "label": "boot %d" % (k + 1), "marker_line": marks[k],
             "includes_file_head": k == 0, "lines": [lo, hi],
             "guard_hits": sum(1 for h in hits if h.segment == k),
             "cap_notices": sum(1 for c in caps if c["segment"] == k),
             "faults": sum(1 for f in faults if f.segment == k)}
            for k, (lo, hi) in enumerate(zip(starts, ends))]


# --------------------------------------------------------------------------------------------- analyse
def analyse(log_path, runner_paths):
    text, nul, size = read_log(log_path)
    sources = [(str(log_path), text)] + [(str(p), read_log(p)[0]) for p in runner_paths]

    started_lines, delim_lines = [], []
    hits, caps, aborts, faults, unparsed = [], [], [], [], []
    pg_seen = 0

    for n, line in enumerate(text.split("\n"), 1):
        if ENGINE_STARTED in line:
            started_lines.append(n)
        if DELIM in line:
            delim_lines.append(n)
        if PG not in line:
            if FAULT_MARK in line or RESET_MARK in line:
                _fault(line, n, started_lines or delim_lines, faults)
            continue
        pg_seen += 1
        if HOST_MARK in line:
            f = parse_guard_fields(line)
            if f is None:
                unparsed.append({"line": n, "reason": "host-pointer line without all six fields",
                                 "text": line.strip()})
                continue
            vals, bad = {}, []
            for name in ("ptr", "offset", "pool_base", "pool_bytes"):
                vals[name] = parse_addr(f[name])
                if vals[name] is None:
                    bad.append("%s=%r" % (name, f[name]))
            if bad:
                unparsed.append({"line": n, "reason": "unparsable field(s): " + ", ".join(bad),
                                 "text": line.strip()})
                continue
            hits.append(Hit(line=n, segment=0, where=f["where"], ptr=vals["ptr"],
                            ptr_raw=f["ptr"], offset=vals["offset"], base=vals["pool_base"],
                            pool_bytes=vals["pool_bytes"], detail=f["detail"]))
            continue
        m = CAP_RE.search(line)
        if m:
            caps.append({"line": n, "where": m.group("where"), "cap": int(m.group("cap"))})
            continue
        if ABORT_MARK in line:
            aborts.append({"line": n})
            continue
        unparsed.append({"line": n, "reason": "unrecognised ptr-guard line form",
                         "text": line.strip()})

    # ---- segmentation: 'engine started:' is authoritative, the older delimiter is the fallback.
    marks = started_lines or delim_lines
    boots = len(marks)
    for h in hits:
        h.segment = segment_of(h.line, marks)
    for c in caps:
        c["segment"] = segment_of(c["line"], marks)
    for a in aborts:
        a["segment"] = segment_of(a["line"], marks)
    for f in faults:
        f.segment = segment_of(f.line, marks)

    runner_state, evidence, strong_armed = scan_arming(sources)

    # Which boots can be shown armed.  A boot with a ptr-guard line of its own is armed by it.  The
    # runner's /proc proof names one live process, so it can only be attributed to a boot when the
    # log holds exactly one; with several it is evidence that the guard works here, not which boot.
    armed_segments = {h.segment for h in hits} | {c["segment"] for c in caps} \
        | {a["segment"] for a in aborts}
    if strong_armed and boots <= 1:
        armed_segments |= {0}

    notes = []
    segmentation_failed = None
    if not marks and (faults or hits):
        segmentation_failed = ("no 'engine started:' and no '%s' line: this log holds %d fault(s) "
                               "and %d guard line(s) but no boot boundary, so two boots could be "
                               "merged and one boot's guard hit could answer another boot's fault. "
                               "Refusing to analyse; use a log that carries its engine-start lines"
                               % (DELIM, len(faults), len(hits)))
    elif marks and marks[0] > 1 and any(1 <= x < marks[0] for x in
                                        [h.line for h in hits] + [f.line for f in faults]):
        segmentation_failed = ("a guard or fault line appears before the first boot marker (line %d "
                               "of %d): its boot is unknown, so it cannot be attributed" % (marks[0],
                                                                                          len(text.split("\n"))))

    for fl in faults:
        seg_hits = [h for h in hits if h.segment == fl.segment]
        seg_caps = sum(1 for c in caps if c["segment"] == fl.segment)
        seg_state = ARMED if fl.segment in armed_segments else (
            NOT_ARMED if runner_state == NOT_ARMED else UNKNOWN)
        judge(fl, seg_hits, seg_state, seg_caps, log_has_guard=bool(pg_seen))

    # ---- per-where table: every distinct where, marked, counted.
    counts = {}
    for h in hits:
        e = counts.setdefault(h.where, {"where": h.where, "hits": 0, "segments": set(),
                                        "expected": is_expected(h.where),
                                        "expected_because": expected_reason(h.where),
                                        "capped_notice": False})
        e["hits"] += 1
        e["segments"].add(h.segment)
    for c in caps:
        e = counts.setdefault(c["where"], {"where": c["where"], "hits": 0, "segments": set(),
                                           "expected": is_expected(c["where"]),
                                           "expected_because": expected_reason(c["where"]),
                                           "capped_notice": False})
        e["capped_notice"] = True
        e["segments"].add(c["segment"])
    wheres = []
    for e in sorted(counts.values(), key=lambda x: (-x["hits"], x["where"])):
        e["segments"] = sorted(e["segments"])
        e["count_is_lower_bound"] = e["capped_notice"]
        wheres.append(e)

    # ---- log-level verdict: per-fault answers already exist; this only picks the exit code.
    verdicts = [f.verdict for f in faults]
    if segmentation_failed:
        verdict, code = "SEGMENTATION FAILED", EXIT_USAGE
        notes.append(segmentation_failed)
        notes.append("every fault's per-segment verdict is printed below, but no exit code may be "
                     "read as a result")
    elif "TRUE HIT" in verdicts:
        verdict, code = "TRUE HIT", EXIT_TRUE_HIT
        if len(faults) > 1:
            notes.append("exit 3 because at least one of the %d faults is a TRUE HIT: a call site "
                         "that leaked is not cancelled by another fault that did not; the others "
                         "keep their own verdicts" % len(faults))
    elif "UNDECIDABLE" in verdicts:
        verdict, code = "UNDECIDABLE", EXIT_USAGE
        notes.append("a fault line printed no address, so it can be neither a true hit nor a clean "
                     "negative; exit 2 so it cannot be mistaken for either")
    elif "NEGATIVE" in verdicts:
        verdict, code = "NEGATIVE", EXIT_NEGATIVE
    elif "CRASH (NO ADDRESS)" in verdicts:
        verdict, code = "CRASH (NO ADDRESS)", EXIT_TRUE_HIT
        notes.append("%d fault line(s) print no address (a GPU reset): the run did not complete, so "
                     "this exits 3 like the runner's own fault count, never 0"
                     % sum(1 for f in faults if f.verdict == "CRASH (NO ADDRESS)"))
    elif faults:
        verdict, code = "GUARD ABSENT", EXIT_NOT_ARMED
    elif aborts:
        verdict, code = "ABORTED", EXIT_TRUE_HIT
        notes.append("the guard aborted at an unexpected seam (line %s): exit 3 says a host pointer "
                     "was caught, but the log holds NO kernel fault line, so the TRUE HIT equality "
                     "test could not be run - this is not a NO FAULT result"
                     % ", ".join(str(a["line"]) for a in aborts))
    elif not hits and not caps and runner_state != ARMED:
        verdict, code = "GUARD ABSENT", EXIT_NOT_ARMED
    else:
        verdict, code = "NO FAULT", EXIT_OK

    # ---- notes
    if nul:
        notes.append("%d NUL byte(s) stripped before parsing" % nul)
    if verdict == "NO FAULT" and not hits and not caps:
        notes.append("armed and no fault, with zero guard lines: the guard prints only when a "
                     "pool-range pointer reaches one of its call sites, so an empty guard is the "
                     "expected clean shape - not a missing instrument")
    if not pg_seen and verdict != "NO FAULT":
        notes.append("the log contains no 'strata ptr-guard:' line at all: INSTRUMENT NOT ARMED")
    if runner_state == UNKNOWN and verdict in ("GUARD ABSENT", "NO FAULT"):
        notes.append("no --runner-log arming proof was supplied; a log with no guard line cannot be "
                     "told from an unguarded run, so it is not reported as a result")
    if pg_seen and runner_state == NOT_ARMED:
        notes.append("the runner's arming check says not-armed, but the log holds %d 'strata "
                     "ptr-guard:' line(s): the printed lines win for the boots that printed them" % pg_seen)
    if boots > 1:
        notes.append("the log spans %d engine start(s) ('engine started:' x%d, delimiter x%d); every "
                     "fault is attributed to its own segment" % (boots, len(started_lines),
                                                                  len(delim_lines)))
    elif not started_lines and delim_lines:
        notes.append("no 'engine started:' line: boots are split on the older '%s' delimiter only" % DELIM)
    if delim_lines and len(delim_lines) != len(started_lines) and started_lines:
        notes.append("'engine started:' x%d but delimiter x%d: at least one boot never reached the "
                     "serving path, so the boot count is the larger of the two"
                     % (len(started_lines), len(delim_lines)))
    if boots > 1 and strong_armed:
        notes.append("the runner's /proc arming proof cannot be attributed to one boot of a "
                     "multi-boot log, so each boot is armed only by its own guard lines")
    if caps:
        notes.append("%d cap notice(s): only 4 full lines per where are printed, so a capped where's "
                     "count is a LOWER BOUND" % len(caps))
    if aborts and verdict != "ABORTED":
        notes.append("the guard aborted at an unexpected seam (line %s): the run ended there"
                     % ", ".join(str(a["line"]) for a in aborts))
    dup = {}
    for f in faults:
        if f.addr is not None:
            dup.setdefault((f.node, f.addr), []).append(f.line)
    for (node, addr), at in dup.items():
        if len(at) > 1:
            notes.append("node %s address %s faults on %d lines (%s): each occurrence was judged on "
                         "its own" % (node, fmt_addr(addr), len(at), ", ".join(str(x) for x in at)))

    report = {
        "schema": SCHEMA,
        "log": str(log_path),
        "log_bytes": size,
        "nul_bytes_stripped": nul,
        "boots": {"count": boots, "marker": "engine started:" if started_lines else DELIM,
                  "engine_started_lines": started_lines, "delimiter_lines": delim_lines,
                  "segments": segment_table(marks, hits, caps, faults, len(text.split("\n")))},
        "arming": {"runner_state": runner_state, "strong_armed_lines": strong_armed,
                   "armed_segments": sorted(armed_segments), "evidence": evidence},
        "guard": {"ptr_guard_lines": pg_seen, "host_pointer_hits": len(hits),
                  "cap_notices": caps, "aborts": aborts, "unparsed": unparsed, "wheres": wheres},
        "faults": [{"index": i + 1, "line": f.line, "segment": f.segment, "kind": f.kind,
                    "node": f.node, "agent_handle": f.agent,
                    "address_hex": None if f.addr is None else "0x%x" % f.addr,
                    "address_dec": f.addr, "address_text": fmt_addr(f.addr),
                    "verdict": f.verdict, "why": f.why,
                    "matched_lines": [dict(m["hit"].brief(), reason=m["reason"]) for m in f.matches],
                    "ambiguous_lines": [dict(m["hit"].brief(), reason=m["reason"])
                                        for m in f.ambiguous],
                    "notes": f.notes, "raw": f.raw}
                   for i, f in enumerate(faults)],
        "verdict": verdict,
        "exit_code": code,
        "notes": notes,
    }
    return report


# ---------------------------------------------------------------------------------------------- print
def print_report(rep):
    w = sys.stdout.write
    w("\nGUARD VERDICT: %s   (exit %d)\n" % (rep["verdict"], rep["exit_code"]))
    w("log: %s  (%d bytes, %d NUL stripped)\n"
      % (rep["log"], rep["log_bytes"], rep["nul_bytes_stripped"]))
    b, a, g = rep["boots"], rep["arming"], rep["guard"]
    w("boots: %d engine start(s) ['engine started:' x%d, delimiter x%d]\n"
      % (b["count"], len(b["engine_started_lines"]), len(b["delimiter_lines"])))
    w("arming: runner says %s (%d strong proof(s)); boots shown armed: %s\n"
      % (a["runner_state"].upper(), a["strong_armed_lines"],
         ", ".join(str(s + 1) for s in a["armed_segments"]) or "none"))
    for e in a["evidence"]:
        w("        %-12s %s:%d  %s\n" % (e["kind"], Path(e["source"]).name, e["line"], e["text"][:110]))
    w("guard: %d 'strata ptr-guard:' line(s) - %d host-pointer hit(s), %d cap notice(s), %d unparsed\n"
      % (g["ptr_guard_lines"], g["host_pointer_hits"], len(g["cap_notices"]), len(g["unparsed"])))
    if g["wheres"]:
        w("where counts:\n")
        for wh in g["wheres"]:
            tag = ("EXPECTED[%s]" % wh["expected_because"]) if wh["expected"] else "unexpected"
            w("  %-5d %-48s %s%s\n" % (wh["hits"], wh["where"], tag,
                                       " (>=, capped)" if wh["count_is_lower_bound"] else ""))
    for u in g["unparsed"]:
        w("  UNPARSED line %d (%s): %s\n" % (u["line"], u["reason"], u["text"][:200]))
    if not rep["faults"]:
        w("faults: none\n")
    for f in rep["faults"]:
        w("fault %d  [segment %d, boot %d of %d]  node=%s agent=%s  address %s\n"
          % (f["index"], f["segment"], f["segment"] + 1, max(b["count"], 1), f["node"],
             f["agent_handle"], f["address_text"]))
        w("  -> %s\n     %s\n" % (f["verdict"], f["why"]))
        for m in f["matched_lines"]:
            w("     call site: where=%s offset=%s pool_base=%s pool_bytes=%s detail=%s [line %d] (%s)\n"
              % (m["where"], m["offset"], m["pool_base"], m["pool_bytes"], m["detail"], m["line"],
                 m["reason"]))
        for m in f["ambiguous_lines"]:
            w("     %s line %d: where=%s ptr=%s offset=%s  %s\n"
              % ("EXPECTED-SEAM" if m["expected_seam"] else "AMBIGUOUS",
                 m["line"], m["where"], m["ptr_text"], m["offset"], m["reason"]))
        for n in f["notes"]:
            w("     note: %s\n" % n)
    if rep["notes"]:
        w("notes:\n")
        for n in rep["notes"]:
            w("  - %s\n" % n)
    w("\n")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Verdict on a STRATA_PTR_GUARD engine log: true hit, negative, no fault, or unarmed.")
    ap.add_argument("log", help="engine log (read as bytes; NULs stripped before parsing)")
    ap.add_argument("--runner-log", action="append", default=[], metavar="PATH",
                    help="diag_boot.sh's own output, carrying the STRATA_PTR_GUARD arming proof "
                         "(repeatable; not the port_ab_boot child log)")
    ap.add_argument("--json", metavar="PATH", help="write the JSON summary here ('-' = stdout)")
    a = ap.parse_args(argv)

    for p in [a.log] + list(a.runner_log):
        try:
            if not Path(p).is_file():
                sys.stderr.write("guard_verdict: not a readable file: %s\n" % p)
                return EXIT_USAGE
            Path(p).read_bytes()
        except OSError as e:
            sys.stderr.write("guard_verdict: cannot read %s: %s\n" % (p, e))
            return EXIT_USAGE

    rep = analyse(a.log, a.runner_log)
    print_report(rep)
    blob = json.dumps(rep, indent=2, default=str)
    if a.json and a.json != "-":
        try:
            Path(a.json).write_text(blob + "\n")
        except OSError as e:
            sys.stderr.write("guard_verdict: cannot write %s: %s\n" % (a.json, e))
            return EXIT_USAGE
        sys.stdout.write("JSON: %s\n" % a.json)
    else:
        sys.stdout.write(blob + "\n")
    return rep["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
