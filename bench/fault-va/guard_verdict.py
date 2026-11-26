#!/usr/bin/env python3
"""guard_verdict.py - whose pointer was it? One verdict per kernel fault, from a guarded engine log.

WHAT IT ANSWERS.  The diagnostic engine (commit a88212a72a, src/core/ptr_guard.cpp) prints every
pool-range pointer it sees on a device path:

    strata ptr-guard: HOST POINTER IN DEVICE PATH: where=%s ptr=%p offset=%llu pool_base=%p pool_bytes=%llu detail=%s
    strata ptr-guard: expected seam where=%s capped at %u lines (a known host handoff); further hits are counted, not printed
    strata ptr-guard: aborting (STRATA_PTR_GUARD_ABORT=1)
    strata ptr-guard: repeated: where=%s offset=0x%llx ptr=%p hits=%llu
    strata ptr-guard: dedup summary: distinct where+offset=%zu reused=%llu suppressed_hits=%llu ceiling_reached=%d ceiling_skips=%llu
    strata ptr-guard: dedup ceiling of %zu distinct offsets reached: NEW offsets are no longer printed, this seam's output is a LOWER BOUND

and the kernel reports a fault as

    Memory access fault by GPU node-<n> (Agent handle: <hex>) on address 0x<hex>. Reason: Page not present or supervisor privilege.

THE DECISION.  Exact equality is the right test for a pointer HANDED to a copy, but a copy
faults anywhere INSIDE the range it was told to copy.  A guarded pointer is a blob START, so a
fault 126 KiB into a 2.6 MB copy is a hit on the copy, not an unrelated address.  The new engine
build therefore appends the copy length to each fill-boundary line as the last token of detail:
'detail=layer=47 expert=210 slot=1943 fill=queued_staged bytes=2662400'.

  TRUE HIT                some guard line's ptr EQUALS the fault address (integers).  That line's
                          where=/offset=/detail= names the call site.  Exit 3.
                          An EXPECTED seam (a known host handoff) NEVER scores TRUE HIT, however
                          exactly ptr and offset match: those are the engine's own intended
                          handoffs.  Expected seams are listed with a count and marked, never
                          filtered out.
  CONTAINED               no exact match, but a guard line carrying bytes=<n>, printed BEFORE the
                          fault, has ptr <= address < ptr + n: a guarded copy-source range contains
                          the fault address.  Every containing line is listed and the last of them
                          is marked nearest-preceding.  Exit 3.
  OUTSIDE GUARDED RANGES  ranges were testable (the boot has bytes= lines) and none contains the
                          address.  Exit 4.  Says only what was tested.
  UNRESOLVED              the log records no copy lengths at all (no bytes= token), so containment
                          cannot be tested: it neither confirms nor excludes a copy overrunning
                          from a guarded source.  Exit 4.
  NO FAULT                the run completed without a fault.  Exit 0, and only when arming is
                          proven: a run that was never armed must never be reported as clean.
  GUARD ABSENT            no usable 'strata ptr-guard:' evidence for this fault's own boot: the
                          instrument was not armed there, so the run proves nothing.  Exit 5.

No verdict states a cause the log does not support.  Exact equality alone never justifies naming
one: it answers only whether a handed-over pointer was reproduced.  What the log does not record is
reported as not tested, not filled in with a guess.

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
        generate:pin_blobs.register                 conversation:*
    A conversation:<site> line is a conversation-cache copy operand (role=src|dst, buf=<name>,
    bytes=<n>).  An exact ptr match there is an expected-seam match, never TRUE HIT; an address
    inside its recorded range is CONTAINED, naming the site and role.  in_pool=0 does not exclude
    a line: an out-of-pool operand is exactly the interesting case.
  * Anything that looks like a guard line but does not parse is reported as UNPARSED with its raw
    text.  A fault line with no address, or a bare 'GPU reset', is CRASH/UNDECIDABLE - never NO
    FAULT, because the run did not complete.
  * A '... capped at N lines' notice means later hits at that where were counted by the engine but
    NOT printed, so that where's count is a lower bound.
  * Containment is only tested against lines printed BEFORE the fault.  A bytes= line written after
    the crash cannot describe the copy that faulted.
  * Each fault gets a CONTEXT block: the last five guard lines printed before it, each with its
    signed distance from the fault address (positive = the pointer is below the address), and the
    seam mix of its boot.
  * The guard's own dedup output is recognised, not parsed as damage: 'repeated:' lines are counted
    per where as repeats (never hit candidates), the 'dedup summary:' is read, and the ceiling
    notice is named.  Only a genuinely unknown ptr-guard form is reported UNPARSED.  Printed counts
    are DISTINCT offsets, so repeats are reported beside them.
  * With --manifest every fill-boundary line carrying layer= and bytes= is checked against the
    manifest's blob_bytes for that layer.  The result is LENGTHS MATCH MANIFEST or LENGTH MISMATCH;
    a mismatch exits 2 unless the fault verdict is already stronger (3).  A line with layer= but no
    bytes= is UNCHECKED, never a mismatch.
  * The guard's own dedup output is recognised, not parsed as damage: 'repeated:' lines are counted
    per where as repeats (never as hit candidates), the 'dedup summary:' is read, and the ceiling
    notice is named.  Only a genuinely unknown ptr-guard form is reported UNPARSED.  A 'repeated:'
    line means the offset was already printed once, so printed counts are DISTINCT offsets and the
    repeats are reported beside them.
  * With --manifest, every fill-boundary line that carries layer= and bytes= is checked against the
    manifest's blob_bytes for that layer (native_experts.txt: field 1 layer, field 5 blob_bytes,
    '#' comments).  The result is LENGTHS MATCH MANIFEST or LENGTH MISMATCH; a mismatch invalidates
    the containment premise, so it exits 2 unless the fault verdict is already stronger (3).  Lines
    with layer= but no bytes= are UNCHECKED, never mismatches.

EXIT CODES: 0 no fault, 3 true hit or contained, 4 outside guarded ranges or unresolved, 5
instrument not armed, 2 usage/unreadable or analysis refused (segmentation failed, a fault with no
address, an unreadable manifest, or a copy length that disagrees with the manifest).

USAGE:
    guard_verdict.py LOG [--runner-log RUNNER_LOG ...] [--json PATH|-] [--manifest PATH]

  --runner-log   the diag runner's OWN output (diag_boot.sh's stdout/stderr - not the port_ab_boot
                 child log).  It carries the arming proof
                 '[...] guard arrived: STRATA_PTR_GUARD=1 (read from /proc/<pid>/environ)'.
                 Optional, but without proof of arming a log with no guard line is INSTRUMENT NOT
                 ARMED, which is not a result either way.
  --manifest     native_experts.txt (first line '#', then 'layer gu_type d_type offset blob_bytes
                 ...').  Every fill-boundary line carrying layer= and bytes= is checked against
                 blob_bytes(layer); a mismatch invalidates the containment premise.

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
# conversation:<site> lines are the conversation-cache copy operands (role=src|dst buf=<name>
# bytes=<n>).  They are legitimate host handoffs like the others: an exact ptr match there is not
# an unexpected seam, and an address inside their recorded range is CONTAINED.
EXPECTED_PREFIX = ("pool_adapter:", "conversation:")

HEX = "0123456789abcdefABCDEF"

EXIT_OK, EXIT_USAGE, EXIT_TRUE_HIT, EXIT_OUTSIDE, EXIT_NOT_ARMED = 0, 2, 3, 4, 5
EXIT_NEGATIVE = EXIT_OUTSIDE          # the old name, kept so callers' imports still work

FAULT_RE = re.compile(
    r"Memory access fault by GPU node-(?P<node>\d+)\s*"
    r"\(Agent handle:\s*(?P<agent>[^)]*)\)"
    r"(?:\s+on address\s+(?P<addr>[^\s.]+)\s*\.?)?")
CAP_RE = re.compile(r"strata ptr-guard: expected seam where=(?P<where>.*?) capped at (?P<cap>\d+) lines")
# The copy length the new engine build appends to a fill-boundary line: '... fill=queued_staged
# bytes=2662400'.  Anchored on whitespace or the start, so 'pool_bytes=...' can never match.
BYTES_RE = re.compile(r"(?:^|\s)bytes=(?P<bytes>\d+)(?=\s|$)")
# layer/expert/slot are read from detail for the containment and context lines only.
KV_RE = re.compile(r"(?P<k>[a-z_]+)=(?P<v>[^\s]+)")
LAYER_RE = re.compile(r"(?:^|\s)layer=(?P<layer>\d+)(?=\s|$)")

# The guard's own dedup output.  These are NOT hits and NOT unparsed lines: a 'repeated:' line is
# the count of a deduplicated repeat at an expected seam, and the summary is printed at exit.
REPEATED_RE = re.compile(r"^strata ptr-guard: repeated: where=(?P<where>.+?) "
                         r"offset=(?P<offset>0[xX][0-9a-fA-F]+|\d+) ptr=(?P<ptr>\S+) "
                         r"hits=(?P<hits>\d+)$")
SUMMARY_RE = re.compile(r"^strata ptr-guard: dedup summary: distinct where\+offset=(?P<distinct>\d+) "
                        r"reused=(?P<reused>\d+) suppressed_hits=(?P<suppressed>\d+) "
                        r"ceiling_reached=(?P<ceiling_reached>\d+) ceiling_skips=(?P<skips>\d+)$")
CEILING_RE = re.compile(r"^strata ptr-guard: dedup ceiling of (?P<n>\d+) distinct offsets reached: "
                        r"NEW offsets are no longer printed, this seam's output is a LOWER BOUND$")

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
    bytes: int | None = None        # the copy length this line's handoff covered, when recorded

    @property
    def end(self):
        """One past the last address a copy from this pointer could touch (None when unknown)."""
        return None if self.bytes is None else self.ptr + self.bytes

    def contains(self, addr):
        """Is addr inside the copy range this line opened?  The upper bound is exclusive."""
        return self.bytes is not None and self.ptr <= addr < self.ptr + self.bytes

    def kv(self):
        """detail's key=value tokens (layer, expert, slot, fill, bytes, ...)."""
        return {m.group("k"): m.group("v") for m in KV_RE.finditer(self.detail)}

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
                "pool_bytes": self.pool_bytes, "detail": self.detail, "bytes": self.bytes,
                "range_end_hex": None if self.end is None else "0x%x" % self.end,
                "layer": self.kv().get("layer"), "expert": self.kv().get("expert"),
                "slot": self.kv().get("slot"),
                "role": self.kv().get("role"), "buf": self.kv().get("buf"),
                "in_pool": self.kv().get("in_pool"),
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
    containments: list = field(default_factory=list)
    context: list = field(default_factory=list)
    seam_mix: list = field(default_factory=list)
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
def judge(fault, hits, arming_state, segment_caps=0, log_has_bytes=False, seg_has_bytes=False):
    """One fault's own verdict, from its own segment's guard lines, in line order.

    Never consults another fault and never another segment: a shared appended log must not lend one
    boot's hit - or one boot's arming proof - to another boot's fault.

    Exact equality names the pointer that was handed over.  Containment covers the other half of
    the same question: a copy faults anywhere inside the range it was told to copy, and a guarded
    pointer is the range's START.  So a line carrying bytes=<n> with ptr <= address < ptr + n
    contains the fault address, and the offset inside that range is reported.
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
                         "it; this is neither a true hit nor a resolved address")
        return

    true_hits, ambiguous, expected_matches, containments = [], [], [], []
    for h in hits:
        if h.line >= fault.line:
            fault.notes.append("guard line %d comes AFTER this fault, so it cannot have caused it"
                               % h.line)
            continue
        named = h.ptr == fault.addr
        bad = h.inconsistency()
        exp = is_expected(h.where)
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
            # A known host handoff is never the culprit, however exactly it matches.  It is still
            # listed, and its bytes= range still counts for containment below.
            extra = " ".join("%s=%s" % (k, h.kv()[k]) for k in ("role", "buf", "in_pool")
                             if h.kv().get(k))
            expected_matches.append({"hit": h, "reason":
                                     "EXPECTED SEAM (%s%s): ptr equals the fault address%s, but an "
                                     "expected seam never scores a TRUE HIT"
                                     % (expected_reason(h.where), " " + extra if extra else "",
                                        " and pool_base+offset reconciles"
                                        if bad is None else " though " + bad)})
        elif named:
            ambiguous.append({"hit": h, "reason":
                              "ptr equals the fault address but the line is INTERNALLY "
                              "INCONSISTENT: %s" % bad})
        elif h.offset_addr == fault.addr:
            ambiguous.append({"hit": h, "reason":
                              "pool_base+offset is the fault address but the printed ptr (%s) is "
                              "not; the two fields disagree" % fmt_addr(h.ptr)})
        if h.contains(fault.addr):
            containments.append({"hit": h, "offset_in_range": fault.addr - h.ptr, "hit_line": h.line})

    true_hits.sort(key=lambda m: m["hit"].line)
    containments.sort(key=lambda c: c["hit_line"])
    if containments:
        # The last range printed before the fault is the copy in flight when the kernel faulted.
        containments[-1]["nearest_preceding"] = True
        for c in containments[:-1]:
            c["nearest_preceding"] = False
    fault.matches, fault.ambiguous = true_hits, ambiguous + expected_matches
    fault.containments = containments

    if true_hits:
        fault.verdict = "TRUE HIT"
        first = true_hits[0]["hit"]
        fault.why = ("guard line %d (where=%s, offset=%d, detail=%s) carries ptr=%s, the fault "
                     "address; the address was handed over as this exact pointer"
                     % (first.line, first.where, first.offset, first.detail, fmt_addr(first.ptr)))
        return

    if containments:
        nearest = containments[-1]
        h = nearest["hit"]
        fault.verdict = "CONTAINED"
        fault.why = ("a guarded copy-source range contains the fault address: guard line %d "
                     "(where=%s, ptr=%s, bytes=%d) was printed before the fault and covers "
                     "[0x%x, 0x%x); the fault address is %d bytes into that range (detail=%s)%s"
                     % (h.line, h.where, fmt_addr(h.ptr), h.bytes, h.ptr, h.end,
                        nearest["offset_in_range"], h.detail,
                        ("; role=%s buf=%s" % (h.kv().get("role"), h.kv().get("buf")))
                        if h.kv().get("role") or h.kv().get("buf") else ""))
        if len(containments) > 1:
            fault.why += (". %d containing line(s) in all; the last printed before the fault is "
                          "marked nearest-preceding" % len(containments))
        return

    if not hits and arming_state != ARMED:
        # Arming is PER SEGMENT.  A boot that printed no guard evidence of its own cannot support
        # a conclusion about the pointer path, even if another boot shows the guard was armed.
        fault.verdict = "GUARD ABSENT"
        fault.why = ("no 'strata ptr-guard:' line was printed in this fault's own boot and this "
                     "boot is not shown armed (%s): a boot without guard evidence proves nothing "
                     "about the pointer path. Arming is judged per segment; evidence from another "
                     "boot is not lent across"
                     % ("arming is not-armed" if arming_state == NOT_ARMED else
                        "the /proc proof names one process and this log spans several boots"))
        return

    if seg_has_bytes or log_has_bytes:
        fault.verdict = "OUTSIDE GUARDED RANGES"
        tested = sum(1 for h in hits if h.bytes is not None and h.line < fault.line)
        fault.why = ("no guarded copy-source range contains %s: %d range(s) with a recorded copy "
                     "length (bytes=<n>) were printed before this fault, none contains the "
                     "address, and no guard line's ptr equals it either. TESTED: exact pointer "
                     "equality, and containment in every range whose length this log records. "
                     "NOT TESTED: any copy whose source was never guarded, and any handoff whose "
                     "length was not recorded" % (fmt_addr(fault.addr), tested))
        if not seg_has_bytes:
            fault.why += (". This boot recorded no lengths of its own; the ranges counted belong "
                          "to other boots and cannot speak for this one")
            fault.notes.append("this boot printed no bytes= line: the OUTSIDE test is weaker here")
    else:
        fault.verdict = "UNRESOLVED"
        fault.why = ("no guard line in this log carries a copy length (bytes=<n>), so containment "
                     "cannot be tested: exact equality failed, but a copy from a guarded pointer "
                     "may still have faulted anywhere inside the range it was given. This log "
                     "neither confirms nor excludes that; rebuild the engine so fill-boundary "
                     "lines end with 'bytes=<n>' and re-run")

    if not hits:
        fault.why += (". No full guard line was printed in this boot (only cap notices, if any), so "
                      "the guard had no hit to compare")
        if arming_state != ARMED:
            fault.why += (". THIS BOOT IS NOT SHOWN ARMED: the runner's /proc proof names one live "
                          "process, and in a multi-boot log it cannot be attributed to this boot")
    for m in expected_matches:
        h = m["hit"]
        fault.why += (". The matching pointer is at the EXPECTED seam where=%s (line %d, offset=%d, "
                      "detail=%s): ptr=%s equals the fault address, but %s is a known host handoff "
                      "and an expected seam never scores a TRUE HIT"
                      % (h.where, h.line, h.offset, h.detail, fmt_addr(h.ptr), h.where))
    if ambiguous:
        fault.why += (". %d guard line(s) matched only partially and are AMBIGUOUS: listed with the "
                      "fault, counted for nothing" % len(ambiguous))
    if segment_caps:
        fault.why += (". CAVEAT: %d cap notice(s) in this boot mean later hits at those wheres were "
                      "counted by the engine but NOT printed" % segment_caps)


def _fault(line, n, marks, faults):
    m = FAULT_RE.search(line)
    if m:
        tok = m.group("addr")
        faults.append(Fault(line=n, segment=segment_of(n, marks), node=int(m.group("node")),
                            agent=m.group("agent").strip(), addr=parse_addr(tok), raw=line.strip()))
        return
    faults.append(Fault(line=n, segment=segment_of(n, marks), node=None, agent="?", addr=None,
                        raw=line.strip(), kind="reset"))


# ------------------------------------------------------------------------------------------ manifest
def load_manifest(path):
    """layer -> blob_bytes from native_experts.txt (first line '#', then 'layer gu d off bytes ...')."""
    rows, dup = {}, []
    for n, line in enumerate(Path(path).read_text(errors="replace").splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        f = s.split()
        if len(f) < 5:
            raise ValueError("line %d has %d field(s), need at least 5: %r" % (n, len(f), s[:120]))
        try:
            layer, blob = int(f[0]), int(f[4])
        except ValueError:
            raise ValueError("line %d: layer/blob_bytes not integers: %r" % (n, s[:120]))
        if layer in rows and rows[layer] != blob:
            dup.append((n, layer, rows[layer], blob))
        rows.setdefault(layer, blob)
    return rows, dup


def check_lengths(hits, manifest):
    """Does every recorded copy length equal the manifest's blob_bytes for its layer?"""
    checked, unchecked_no_bytes, unchecked_no_layer = 0, 0, 0
    layers, mismatches, seen = set(), [], set()
    for h in hits:
        m = LAYER_RE.search(h.detail)
        layer = m.group("layer") if m else None
        if h.bytes is None:
            if layer is not None:
                unchecked_no_bytes += 1
            continue
        if layer is None:
            unchecked_no_layer += 1
            continue
        checked += 1
        layers.add(layer)
        want = manifest.get(int(layer)) if layer.isdigit() else None
        key = (layer, h.bytes)
        if want is None:
            if key not in seen:
                seen.add(key)
                mismatches.append({"line": h.line, "where": h.where, "layer": layer,
                                   "bytes": h.bytes, "manifest_blob_bytes": None,
                                   "reason": "layer %s is not in the manifest" % layer})
        elif want != h.bytes:
            if key not in seen:
                seen.add(key)
                mismatches.append({"line": h.line, "where": h.where, "layer": layer,
                                   "bytes": h.bytes, "manifest_blob_bytes": want,
                                   "reason": "bytes=%d but the manifest's blob_bytes for layer %s "
                                             "is %d (difference %+d)"
                                             % (h.bytes, layer, want, h.bytes - want)})
    mismatches.sort(key=lambda m: m["line"])
    return {"checked": checked, "distinct_layers": sorted(int(x) for x in layers),
            "unchecked_no_bytes": unchecked_no_bytes, "unchecked_no_layer": unchecked_no_layer,
            "mismatches": mismatches[:10], "mismatch_count": len(mismatches),
            "result": "LENGTH MISMATCH" if mismatches else "LENGTHS MATCH MANIFEST"}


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
def analyse(log_path, runner_paths, manifest_path=None):
    text, nul, size = read_log(log_path)
    sources = [(str(log_path), text)] + [(str(p), read_log(p)[0]) for p in runner_paths]

    started_lines, delim_lines = [], []
    hits, caps, aborts, faults, unparsed = [], [], [], [], []
    repeats, dedup_summaries, ceilings = [], [], []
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
            bm = BYTES_RE.search(f["detail"])
            hits.append(Hit(line=n, segment=0, where=f["where"], ptr=vals["ptr"],
                            ptr_raw=f["ptr"], offset=vals["offset"], base=vals["pool_base"],
                            pool_bytes=vals["pool_bytes"], detail=f["detail"],
                            bytes=int(bm.group("bytes")) if bm else None))
            continue
        m = CAP_RE.search(line)
        if m:
            caps.append({"line": n, "where": m.group("where"), "cap": int(m.group("cap"))})
            continue
        if ABORT_MARK in line:
            aborts.append({"line": n})
            continue
        m = REPEATED_RE.search(line)
        if m:
            repeats.append({"line": n, "where": m.group("where"),
                            "offset": parse_addr(m.group("offset")), "ptr": parse_addr(m.group("ptr")),
                            "hits": int(m.group("hits"))})
            continue
        m = SUMMARY_RE.search(line)
        if m:
            dedup_summaries.append({"line": n, **{k: int(m.group(k)) for k in
                                                  ("distinct", "reused", "suppressed",
                                                   "ceiling_reached", "skips")}})
            continue
        m = CEILING_RE.search(line)
        if m:
            ceilings.append({"line": n, "distinct_offsets": int(m.group("n"))})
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

    log_has_bytes = any(h.bytes is not None for h in hits)
    for fl in faults:
        seg_hits = [h for h in hits if h.segment == fl.segment]
        seg_caps = sum(1 for c in caps if c["segment"] == fl.segment)
        seg_state = ARMED if fl.segment in armed_segments else (
            NOT_ARMED if runner_state == NOT_ARMED else UNKNOWN)
        judge(fl, seg_hits, seg_state, seg_caps, log_has_bytes=log_has_bytes,
              seg_has_bytes=any(h.bytes is not None for h in seg_hits))
        # context: the last 5 guard lines printed before the fault, in its own boot.
        before = [h for h in seg_hits if h.line < fl.line]
        fl.context = [{"line": h.line, "where": h.where, "ptr": h.ptr, "ptr_text": fmt_addr(h.ptr),
                       "bytes": h.bytes, "detail": h.detail,
                       "delta": None if fl.addr is None else fl.addr - h.ptr,
                       "contains": fl.addr is not None and h.contains(fl.addr)}
                      for h in before[-5:]]
        mix = {}
        for h in seg_hits:
            mix[h.where] = mix.get(h.where, 0) + 1
        fl.seam_mix = [{"where": w, "hits": c}
                       for w, c in sorted(mix.items(), key=lambda kv: (-kv[1], kv[0]))]

    # ---- per-where table: every distinct where, marked, with printed hits and dedup repeats apart.
    # 'printed' counts DISTINCT (where, offset) lines; a 'repeated:' line reports how many further
    # hits shared an offset already printed.  Keeping them separate is what lets a reader see that
    # e.g. 290,625 printed lines were all first hits while 82,550 offsets had repeats.
    counts = {}

    def entry(where):
        return counts.setdefault(where, {"where": where, "printed": 0, "repeat_lines": 0,
                                         "repeated_hits": 0, "repeat_hits_total": 0,
                                         "segments": set(), "expected": is_expected(where),
                                         "expected_because": expected_reason(where),
                                         "capped_notice": False, "ceiling_notice": False})

    for h in hits:
        e = entry(h.where)
        e["printed"] += 1
        e["segments"].add(h.segment)
    for c in caps:
        e = entry(c["where"])
        e["capped_notice"] = True
        e["segments"].add(c["segment"])
    for r in repeats:
        e = entry(r["where"])
        e["repeat_lines"] += 1
        e["repeated_hits"] += max(0, r["hits"] - 1)
        e["repeat_hits_total"] += r["hits"]
        e["segments"].add(segment_of(r["line"], marks))
    for c in ceilings:
        e["ceiling_notice"] = True
    wheres = []
    for e in sorted(counts.values(), key=lambda x: (-x["printed"], -x["repeat_lines"], x["where"])):
        e["segments"] = sorted(e["segments"])
        e["count_is_lower_bound"] = e["capped_notice"] or e["ceiling_notice"]
        e["hits"] = e["printed"]          # the old key, kept for existing consumers
        wheres.append(e)

    # ---- log-level verdict: per-fault answers already exist; this only picks the exit code.
    verdicts = [f.verdict for f in faults]
    if segmentation_failed:
        verdict, code = "SEGMENTATION FAILED", EXIT_USAGE
        notes.append(segmentation_failed)
        notes.append("every fault's per-segment verdict is printed below, but no exit code may be "
                     "read as a result")
    elif "TRUE HIT" in verdicts or "CONTAINED" in verdicts:
        verdict = "TRUE HIT" if "TRUE HIT" in verdicts else "CONTAINED"
        code = EXIT_TRUE_HIT
        if len(faults) > 1:
            notes.append("exit 3 because at least one of the %d faults is %s: one copied-from "
                         "address being named is not cancelled by another fault that is not; the "
                         "others keep their own verdicts" % (len(faults), verdict))
    elif "UNDECIDABLE" in verdicts:
        verdict, code = "UNDECIDABLE", EXIT_USAGE
        notes.append("a fault line printed no address, so it can be neither a true hit nor a "
                     "resolved address; exit 2 so it cannot be mistaken for either")
    elif "OUTSIDE GUARDED RANGES" in verdicts:
        verdict, code = "OUTSIDE GUARDED RANGES", EXIT_OUTSIDE
    elif "UNRESOLVED" in verdicts:
        verdict, code = "UNRESOLVED", EXIT_OUTSIDE
        notes.append("no copy length (bytes=<n>) was recorded, so containment could not be tested; "
                     "exit 4 keeps it apart from a clean run but it is not a result either way")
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

    # ---- copy lengths against the pack manifest (--manifest)
    manifest_rep = None
    if manifest_path is not None:
        manifest, dup = load_manifest(manifest_path)
        manifest_rep = check_lengths(hits, manifest)
        manifest_rep["path"] = str(manifest_path)
        manifest_rep["manifest_layers"] = len(manifest)
        manifest_rep["duplicate_layer_rows"] = dup
        if manifest_rep["mismatch_count"]:
            notes.append("%d length mismatch(es) against %s: the containment test rests on these "
                         "numbers, so its CONTAINED/OUTSIDE results cannot be trusted until they "
                         "are explained" % (manifest_rep["mismatch_count"], manifest_path))
            if code != EXIT_TRUE_HIT:
                # A mismatch is an invalid premise, not a fault answer: exit 2 (analysis refused).
                code = EXIT_USAGE
                verdict = "LENGTH MISMATCH"
        elif not manifest_rep["checked"]:
            notes.append("no guard line carried both layer= and bytes=, so nothing was checked "
                         "against the manifest")

    # ---- dedup: the guard's own summary, ceiling notice and repeats
    summary = dedup_summaries[-1] if dedup_summaries else None
    dedup_rep = {
        "summary": summary, "summary_present": summary is not None,
        "summary_count": len(dedup_summaries),
        "ceiling_notice": ceilings[0] if ceilings else None,
        "ceiling_present": bool(ceilings),
        "repeat_lines": len(repeats),
        "repeated_hits": sum(max(0, r["hits"] - 1) for r in repeats),
        "repeat_hits_total": sum(r["hits"] for r in repeats),
        "repeats_by_where": [{"where": w["where"], "repeat_lines": w["repeat_lines"],
                              "repeated_hits": w["repeated_hits"],
                              "repeat_hits_total": w["repeat_hits_total"]}
                             for w in wheres if w["repeat_lines"]],
        "lower_bound_wheres": [w["where"] for w in wheres if w["count_is_lower_bound"]],
        "ceiling_skips": (summary or {}).get("skips"),
    }
    if summary is not None and summary.get("ceiling_reached"):
        dedup_rep["ceiling_reached"] = True
    if summary is None:
        notes.append("no 'dedup summary:' line: the summary is printed from atexit, so a hard fault "
                     "kills the process before it. Its absence therefore proves NOTHING about "
                     "repeats - it is not evidence that no hit repeated")
    if ceilings:
        notes.append("the dedup ceiling was reached (line %d, %d distinct offsets): the notice names "
                     "no seam, so from that point NEW offsets were not printed at ANY seam and every "
                     "seam's distinct count is a lower bound, not a total"
                     % (ceilings[0]["line"], ceilings[0]["distinct_offsets"]))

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
                  "cap_notices": caps, "aborts": aborts, "unparsed": unparsed, "wheres": wheres,
                  "repeat_line_count": len(repeats)},
        "dedup": dedup_rep,
        "manifest": manifest_rep,
        "faults": [{"index": i + 1, "line": f.line, "segment": f.segment, "kind": f.kind,
                    "node": f.node, "agent_handle": f.agent,
                    "address_hex": None if f.addr is None else "0x%x" % f.addr,
                    "address_dec": f.addr, "address_text": fmt_addr(f.addr),
                    "verdict": f.verdict, "why": f.why,
                    "matched_lines": [dict(m["hit"].brief(), reason=m["reason"]) for m in f.matches],
                    "ambiguous_lines": [dict(m["hit"].brief(), reason=m["reason"])
                                        for m in f.ambiguous],
                    "containments": [dict(c["hit"].brief(),
                                          offset_in_range=c["offset_in_range"],
                                          nearest_preceding=c["nearest_preceding"])
                                     for c in f.containments],
                    "context": f.context, "seam_mix": f.seam_mix,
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
        w("where counts (printed = distinct lines; repeats = deduplicated hits, never candidates):\n")
        w("  %-9s %-11s %-12s %s\n" % ("printed", "repeat ln", "repeated", "where"))
        for wh in g["wheres"]:
            tag = ("EXPECTED[%s]" % wh["expected_because"]) if wh["expected"] else "unexpected"
            w("  %-9d %-11d %-12d %-46s %s%s\n"
              % (wh["printed"], wh["repeat_lines"], wh["repeated_hits"], wh["where"], tag,
                 " (>=, lower bound)" if wh["count_is_lower_bound"] else ""))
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
        if f["containments"]:
            w("     containing ranges printed before the fault (* = nearest preceding):\n")
            for c in f["containments"]:
                kv = " ".join("%s=%s" % (k, c[k]) for k in
                              ("layer", "expert", "slot", "role", "buf", "in_pool") if c.get(k))
                w("       %s line %d  where=%s  ptr=%s  bytes=%d  range=[%s, %s)  fault is "
                  "%d bytes into it  %s\n"
                  % ("*" if c["nearest_preceding"] else " ",
                     c["line"], c["where"], c["ptr_text"], c["bytes"], c["ptr_hex"],
                     c["range_end_hex"], c["offset_in_range"], kv))
        if f["context"]:
            w("     context: last %d guard line(s) before the fault (distance = fault address - ptr;"
              " positive = ptr below the fault)\n" % len(f["context"]))
            for c in f["context"]:
                d = c["delta"]
                if d is None:
                    dist = "n/a"
                elif d > 0:
                    dist = "+%d (ptr %d below the fault)" % (d, d)
                elif d < 0:
                    dist = "%d (ptr %d above the fault)" % (d, -d)
                else:
                    dist = "0 (exact)"
                w("       %-34s  line %-7d  where=%-46s  ptr=%s  bytes=%s%s\n"
                  % (dist, c["line"], c["where"], c["ptr_text"],
                     "-" if c["bytes"] is None else c["bytes"],
                     "  [CONTAINS the fault address]" if c["contains"] else ""))
        if f["seam_mix"]:
            w("     seam mix (boot %d): %s\n"
              % (f["segment"] + 1,
                 "; ".join("%s %d" % (m["where"], m["hits"]) for m in f["seam_mix"][:8])
                 + ("; ... %d more where(s)" % (len(f["seam_mix"]) - 8)
                    if len(f["seam_mix"]) > 8 else "")))
        for n in f["notes"]:
            w("     note: %s\n" % n)
    d = rep.get("dedup")
    if d:
        if d["summary_present"]:
            s = d["summary"]
            w("dedup summary: present (distinct where+offset=%d, reused=%d, suppressed_hits=%d, "
              "ceiling_reached=%d, ceiling_skips=%d)\n"
              % (s["distinct"], s["reused"], s["suppressed"], s["ceiling_reached"], s["skips"]))
        else:
            w("dedup summary: ABSENT - printed from atexit, so a hard fault kills the process before "
              "it; its absence proves nothing about repeats\n")
        w("dedup repeats: %d line(s), %d repeated hit(s) (sum hits=%d), never hit candidates\n"
          % (d["repeat_lines"], d["repeated_hits"], d["repeat_hits_total"]))
        for r in d["repeats_by_where"][:10]:
            w("  %-46s repeat lines %-8d repeated hits %d\n"
              % (r["where"], r["repeat_lines"], r["repeated_hits"]))
        if d["ceiling_present"]:
            c = d["ceiling_notice"]
            w("dedup ceiling: PRESENT (line %d, %d distinct offsets) - it names no seam, so from "
              "there every seam's distinct count is a LOWER BOUND; ceiling_skips=%s\n"
              % (c["line"], c["distinct_offsets"], d["ceiling_skips"]))
        else:
            w("dedup ceiling: absent (no seam hit the distinct-offset ceiling)\n")
        if d["lower_bound_wheres"]:
            w("  lower-bound seams: %s\n" % ", ".join(d["lower_bound_wheres"][:10]))
    mrep = rep.get("manifest")
    if mrep:
        w("manifest: %s\n" % mrep["path"])
        w("  %s: checked %d fill-boundary line(s) over %d distinct layer(s); %d unchecked (layer= but "
          "no bytes=), %d unchecked (bytes= but no layer=)\n"
          % (mrep["result"], mrep["checked"], len(mrep["distinct_layers"]),
             mrep["unchecked_no_bytes"], mrep["unchecked_no_layer"]))
        for m in mrep["mismatches"]:
            w("  MISMATCH line %d: where=%s layer=%s bytes=%d manifest=%s - %s\n"
              % (m["line"], m["where"], m["layer"], m["bytes"], m["manifest_blob_bytes"],
                 m["reason"]))
        if mrep["mismatch_count"] > len(mrep["mismatches"]):
            w("  ... %d more mismatch(es) in the JSON\n"
              % (mrep["mismatch_count"] - len(mrep["mismatches"])))
    if rep["notes"]:
        w("notes:\n")
        for n in rep["notes"]:
            w("  - %s\n" % n)
    w("\n")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Verdict on a STRATA_PTR_GUARD engine log: TRUE HIT, CONTAINED, OUTSIDE GUARDED "
                    "RANGES, UNRESOLVED, NO FAULT, or GUARD ABSENT.")
    ap.add_argument("log", help="engine log (read as bytes; NULs stripped before parsing)")
    ap.add_argument("--runner-log", action="append", default=[], metavar="PATH",
                    help="diag_boot.sh's own output, carrying the STRATA_PTR_GUARD arming proof "
                         "(repeatable; not the port_ab_boot child log)")
    ap.add_argument("--json", metavar="PATH", help="write the JSON summary here ('-' = stdout)")
    ap.add_argument("--manifest", metavar="PATH",
                    help="native_experts.txt; check every recorded copy length (bytes=<n>) against "
                         "the manifest's blob_bytes for its layer")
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

    if a.manifest is not None:
        try:
            if not Path(a.manifest).is_file():
                sys.stderr.write("guard_verdict: not a readable manifest: %s\n" % a.manifest)
                return EXIT_USAGE
            load_manifest(a.manifest)
        except (OSError, ValueError) as e:
            sys.stderr.write("guard_verdict: cannot use manifest %s: %s\n" % (a.manifest, e))
            return EXIT_USAGE

    rep = analyse(a.log, a.runner_log, a.manifest)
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
