#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
parse_and_compare_ids.py - W6: the STRATA_DBG_FEAT ids-dump parser + comparison.

Implements the COMPARISON PROCEDURE of
bench/fault-va/out/live-racedraw-20261204/ids-dump-window-package-2026-12-04.md
section 5, steps 1-5, with the W1 CORRECTION applied: the per-stage dump files
are named {feat_path}.{stage_lb_} - the suffix is the stage's FIRST LAYER INDEX,
so the ids window's shape (48 layers, layer_split 30) yields RACEIDS1-feat.bin.0
and RACEIDS1-feat.bin.30, NOT .0/.1 as section 5 assumed (package erratum; the
engine code is the truth). Stage files are therefore DISCOVERED by globbing
^{feat_path}.[0-9]+$ and a stage's layer range is derived from the suffixes: a
file suffixed .N holds layers N..(next suffix - 1), the last stage to layers-1.

Record format (candidate-fix-design-2026-12-04.md, "The hook, line by line",
citing prefill.cpp:5061-5064 at the pin): 4 x int32 header {layer, pos, T,
has_router_input}, then T*K u16 ids, then T*K u16 weights (bf16 bits), all
little-endian; K = the engine's routing topk, i.e. the served model's
n_expert_used (src/program/generate.cpp:5585 'int64_t K = g.n_expert_used'; 10
for this model - proven by byte arithmetic + a clean re-parse, 2026-12-04).
--topk DEFAULTS TO 10 to match that engine truth (oracle ruling 2026-12-04:
the default must be right for the production path; the earlier default of 16
was an unvalidated assumption that shifted every record stride and read a clean
dump as a false TORN at record 2 - it happened on the 2026-12-04 rehearsal). A
served model with a different n_expert_used needs --topk N. The synthetic
fixtures are written at K=16 and therefore pass --topk 16. A has_router_input=1 record
additionally carries T*N bf16 router-input elements after the weights; with
STRATA_DBG_FEAT_LAYERS=-1 the window writes none, but the flag being set is
tolerated when --router-input-elems N is given (the payload is skipped and is
not part of either digest).

Checks, one output section each:
  1 PARSE      each stage file alone. posl[64] is a function-static and is
               NEVER reset (prefill.cpp:5060, posl[l & 63] += T at :5078-5079,
               Prefill::reset :1493 does not touch it - parent-verified at the
               pin), so pos is MONOTONIC within a layer across ALL sends and
               chunks and the chain pos -> pos + T must hold between EVERY
               consecutive pair of a layer's records in file order, send
               boundaries included. A broken chain is a TORN file (this catches
               a naive suffix-only stage patch); a truncated/missing LAST record
               is tolerated (the engine never flushes). TORN/corrupt exits 2.
  2 SEGMENT    a send boundary is NOT visible in pos (it never returns - see 1),
               so sends are STRIDE groups: consecutive groups of `chunks`
               records per layer in file order. Assert layers x chunks x groups
               counts (defaults 48 total layers, 8 chunks, 8 sends; the stage
               layer ranges come from the file suffixes, e.g. .0 = 0-29 and
               .30 = 30-47). A count mismatch is REPORTED, never silently
               skipped; exits 3.

               RETRY PASS: a send whose prefill produced NON-FINITE LOGITS is
               sent again, and the hook dumps the re-prefill as ONE EXTRA
               TRAILING group per layer. It is called a RETRY pass, never a
               "wrap": the serve layer re-sends the request once
               (serve/server.py:6706-6716), which re-prefills from token 0; it
               did not wrap anything up.
               The chain cannot see it (pos stays monotonic), so detection is
               here: per layer a stage holds sends_n or sends_n + 1 groups, and
               the extra group must be in EVERY expected layer and in EVERY
               stage file. One trailing complete uniform retry -> noted, exit 0
               (a legitimate window must not read as a count failure); two
               retries, a partial retry, a mixed-layer retry or a one-stage
               retry -> exit 3. The retry check runs BEFORE deficit accounting,
               so a whole LOST send can never be absorbed as a retry.

               HONEST LIMIT (oracle ruling 2026-12-04): only a TRAILING extra
               group is detectable from the dump alone. A NON-trailing extra
               group is invisible here - pos still chains, so the chain passes,
               and a mid-insert shifts every later group of that layer, which
               surfaces as a wall of divergences rather than a clean count
               signal. The cross-check for that case is the engine log, sliced
               from its LAST "engine started" line.
  3 DIGESTS    two sha256 per (send, layer, chunk): one over the ids bytes, one
               over the weights bytes, so "ids differ" and "only weights differ"
               separate cleanly. Optional --digest-out TSV manifest.
  4 DIVERGENCE first (send-pair, chunk, layer, ids-or-weights) difference,
               walking chunk 1 layer by layer (layer 0 first), then chunk 2,
               ...; plus the grouping of sends' ids digests per (layer, chunk).
               Divergence is a RESULT, not an error: exit stays 0. The section
               covers the FIRST sends groups only - when a retry pass exists it
               says so and excludes it, because that trailing group is not a
               ninth send.
  4b RETRY PASS when a retry pass exists: the trailing group compared against
               s1..sN on its own digest table. THIS is the pass that produced
               the reply (the driver records the last pass), so its cone is the
               one that explains the reply sha; the section-4 cone is the
               FAILED pass 1. Marking both keeps a later window from pairing a
               reply sha with a cone that never generated it (2026-12-04).
  5 REPLY SHAS the ab9_driver.py leg records AND the window runner's
               per-request req*.meta.json sidecars (--records DIR, repeatable,
               subdirectories walked) are read and each send's reply sha256
               printed beside its ids grouping - the ids result is read BESIDE
               the reply shas, never instead.

Exit codes: 0 clean parse (divergences allowed, ONE trailing complete uniform
retry pass recognized and noted); 2 parse failure (torn file, corrupt record,
missing stage file); 3 expected-count mismatch (including two retries, a partial
retry, a mixed-layer retry, a one-stage-only retry); 4 usage error.
Exit 4 covers every way the INVOCATION can be wrong rather than the dump: an
unknown flag or an unparsable value (argparse is subclassed so its own errors
exit 4, never 2 - a typo'd command line must not read as a torn dump), a
non-positive --topk, an unreadable/nonexistent dump directory or stage file (the
OSErrors from stage discovery and from reading a stage are both wrapped, so
neither escapes as rc=1 with a traceback), and router-input records present
without --router-input-elems N (a mis-set STRATA_DBG_FEAT_LAYERS). A usage
error is never exit 2. stdlib only.
"""

import argparse
import hashlib
import json
import os
import re
import struct
import sys

HEADER = struct.Struct("<4i")          # {layer, pos, T, has_router_input}
EXIT_OK = 0
EXIT_PARSE = 2                          # torn file / corrupt record / missing stage file
EXIT_COUNT = 3                          # asserted count mismatch
EXIT_USAGE = 4                          # router-input records without --router-input-elems


class ParseError(Exception):
    pass


class UsageError(Exception):
    """The INVOCATION or the window configuration is wrong, not the dump: a
    non-positive --topk, or router-input records present with no
    --router-input-elems N (STRATA_DBG_FEAT_LAYERS mis-set). Its own exit code 4
    keeps a usage error apart from a corrupted dump (exit 2)."""

class Parser(argparse.ArgumentParser):
    """argparse's own error() exits 2, which is EXIT_PARSE - a typo'd flag or an
    unparsable value would then report as TORN, the same false-failure class the
    K correction fixes, one layer up (oracle F1, 2026-12-04). Every command-line
    error is a USAGE error and exits 4."""

    def error(self, message):
        self.print_usage(sys.stderr)
        sys.stderr.write("%s: error: %s (usage error, exit %d - NOT a torn dump)\n"
                         % (self.prog, message, EXIT_USAGE))
        raise SystemExit(EXIT_USAGE)


class Record(object):
    __slots__ = ("layer", "pos", "t", "ids_sha", "weights_sha", "offset")

    def __init__(self, layer, pos, t, ids, weights, offset):
        self.layer = layer
        self.pos = pos
        self.t = t
        self.ids_sha = hashlib.sha256(ids).hexdigest()
        self.weights_sha = hashlib.sha256(weights).hexdigest()
        self.offset = offset


def discover_stage_files(feat, stages_arg):
    """Return [(first_layer, path), ...] sorted by first_layer.

    Default: every file named exactly ^{feat}.<digits>$ (the engine's
    {feat_path}.{stage_lb_} naming). --stages 0,30 supplies the suffixes
    explicitly (for testing) and bypasses the glob."""
    if stages_arg is not None:
        out = []
        for s in stages_arg.split(","):
            s = s.strip()
            if not re.fullmatch(r"\d+", s):
                raise ParseError("--stages: bad suffix %r (digits only, comma-separated)" % s)
            out.append((int(s), feat + "." + s))
        return sorted(out)
    directory = os.path.dirname(feat) or "."
    pattern = re.compile(re.escape(os.path.basename(feat)) + r"\.(\d+)$")
    found = []
    for name in sorted(os.listdir(directory)):
        m = pattern.fullmatch(name)
        if m:
            found.append((int(m.group(1)), os.path.join(directory, name)))
    if not found:
        raise ParseError("no stage files matching %s.<N> in %s" % (feat, os.path.abspath(directory)))
    return sorted(found)


def parse_stage_file(path, args):
    """Read one stage file alone. Returns (records, tail_note) or raises ParseError.

    tail_note is None, or a string describing a tolerated truncated tail."""
    with open(path, "rb") as fh:
        buf = fh.read()
    recs = []
    off = 0
    tail_note = None
    k = args.topk
    while off < len(buf):
        if off + HEADER.size > len(buf):
            tail_note = ("tolerated truncated tail: %d stray byte(s) after the last complete record"
                         % (len(buf) - off))
            break
        layer, pos, t, has_router_input = HEADER.unpack_from(buf, off)
        if layer < 0 or layer >= args.layers:
            raise ParseError("%s: corrupt header at byte %d: layer %d outside [0,%d); if the "
                             "first record fails at a fixed stride, check --topk (K = the model's "
                             "n_expert_used)" % (path, off, layer, args.layers))
        if t <= 0 or t > args.max_t:
            raise ParseError("%s: corrupt header at byte %d: implausible T=%d" % (path, off, t))
        if pos < 0:
            raise ParseError("%s: corrupt header at byte %d: negative pos=%d" % (path, off, pos))
        need = HEADER.size + t * k * 2 * 2
        if has_router_input:
            if args.router_input_elems <= 0:
                raise UsageError("%s: record at byte %d has has_router_input=1 (layer %d); the window "
                                 "runs STRATA_DBG_FEAT_LAYERS=-1 so this is unexpected - pass "
                                 "--router-input-elems N to parse and skip the T*N router-input payload"
                                 % (path, off, layer))
            need += t * args.router_input_elems * 2
        if off + need > len(buf):
            tail_note = ("tolerated truncated tail: LAST record at byte %d (layer %d pos %d T %d) "
                         "short by %d byte(s) - expected (the hook never flushes)"
                         % (off, layer, pos, t, off + need - len(buf)))
            break
        ids_off = off + HEADER.size
        wt_off = ids_off + t * k * 2
        # the weights digest covers EXACTLY the T*K u16 weights: slicing to off + need would
        # fold the T*N router-input payload into weights_sha and destroy the ids-vs-weights split
        recs.append(Record(layer, pos, t, buf[ids_off:wt_off], buf[wt_off:wt_off + t * k * 2], off))
        off += need
    return recs, tail_note


def chain_check(records, chunks):
    """Step 1 torn check + step 2 STRIDE segmentation, one pass per layer.

    Engine truth at the pin (parent-verified): posl[l & 63] is a function-static
    that NOTHING ever resets (prefill.cpp:5060, += T at :5078-5079;
    Prefill::reset :1493 does not touch it), so pos is MONOTONIC within a layer
    across ALL sends and chunks - a send boundary is NOT a pos return.
    Segmentation is therefore a STRIDE: within a layer, a send is the next
    consecutive group of `chunks` records in file order (the hook dumps a
    send's chunks sequentially). The pos -> pos + T chain is ONLY the torn/gap
    check: every consecutive pair of a layer's file-order records must chain,
    ACROSS send boundaries included - any mid-file hole shows as a pos gap and
    exits 2. The lost/partial FINAL record is invisible to the chain (it simply
    is not there); the count step tolerates exactly that one slot, at the last
    group of the stage's last layer.
    Returns ({layer: [[rec, ...], one group per send]}, [torn reasons])."""
    per_layer = {}
    for r in records:
        per_layer.setdefault(r.layer, []).append(r)
    torn = []
    seg = {}
    for layer in sorted(per_layer):
        rs = per_layer[layer]
        for prev, r in zip(rs, rs[1:]):
            if r.pos != prev.pos + prev.t:
                torn.append("layer %d: record at byte %d pos=%d breaks the chain (previous pos=%d "
                            "T=%d -> expected %d): mid-file gap"
                            % (layer, r.offset, r.pos, prev.pos, prev.t, prev.pos + prev.t))
        seg[layer] = [rs[i:i + chunks] for i in range(0, len(rs), chunks)]
    return seg, torn


def compact_layers(layers):
    layers = sorted(layers)
    if not layers:
        return "-"
    out = []
    start = prev = layers[0]
    for x in layers[1:]:
        if x == prev + 1:
            prev = x
            continue
        out.append(str(start) if start == prev else "%d-%d" % (start, prev))
        start = prev = x
    out.append(str(start) if start == prev else "%d-%d" % (start, prev))
    return ",".join(out)


def count_report(seg, expected_layers, chunks, sends_n, tag, lines):
    """Step 2 count assertions, composed with the step 1 tail tolerance.

    RETRY PASS (oracle ruling 2026-12-04, journal f7bd18d66f). When a send's
    prefill produced NON-FINITE LOGITS the serve layer re-sends the request once
    (serve/server.py:6706-6716), which re-prefills from token 0, and the hook
    dumps that re-prefill as ONE EXTRA TRAILING group of `chunks` records in every
    layer. The step 1 chain CANNOT see it (posl is never reset, so pos stays
    monotonic straight across the retry), which is why detection lives here. It
    runs BEFORE any deficit accounting, so a whole LOST send can never be absorbed
    as a retry: per layer a stage must hold either sends_n groups (no retry) or
    sends_n + 1 (the last send retried once), and the extra group must be present
    in EVERY expected layer or in NONE. Anything else - a count outside that pair,
    a retry in some layers only - is a MISMATCH. The retry is POSITIONAL only by
    assumption: a mid-file extra group also keeps pos monotonic and also lands in
    the count window, so the dump cannot tell the two apart - the elog arbitrates.

    Composition, exactly: the step 1 chain walk is per-layer file order, so any
    MID-file record loss is a pos gap -> TORN -> exit 2 before counts run. The
    only deficit that can survive to here is a lost/partial FINAL buffered
    record (the engine never flushes). That is tolerated iff: all expected
    layers present, no extras, no retry MISMATCH, every group exact, and EXACTLY
    ONE slot is short - the LAST group of one layer, by exactly one chunk. The
    last group is index groups_n - 1 with groups_n = sends_n + retry: when a
    retry pass exists the final buffered record belongs to the RETRY pass, not
    to send sends_n, so keying the tolerance on sends_n - 1 would look at the
    wrong group. Every other deficit pattern is a count MISMATCH, reported.

    Returns (problems, tolerated, retry) with retry in {0, 1}."""
    problems = 0
    tolerated = 0
    got = set(seg.keys())
    missing = sorted(expected_layers - got)
    extra = sorted(got - expected_layers)
    if missing:
        problems += 1
        lines.append("%s: MISMATCH layers missing: %s" % (tag, compact_layers(missing)))
    if extra:
        problems += 1
        lines.append("%s: MISMATCH layers present but not expected here: %s "
                     "(a two-stage interleaved file would look like this)" % (tag, compact_layers(extra)))

    # ---- RETRY PASS DETECTION, BEFORE DEFICIT ACCOUNTING ----
    counts = {layer: len(seg[layer]) for layer in sorted(got)}
    odd = {l: c for l, c in counts.items() if c not in (sends_n, sends_n + 1)}
    with_retry = sorted(l for l, c in counts.items() if c == sends_n + 1)
    plain = sorted(l for l, c in counts.items() if c == sends_n)
    retry = 0
    if odd:
        problems += 1
        lines.append("%s: MISMATCH group count outside {%d sends, %d sends + 1 retry}: %s"
                     % (tag, sends_n, sends_n,
                        ", ".join("layer %d has %d" % (l, c) for l, c in sorted(odd.items())[:8])
                        + (" ..." if len(odd) > 8 else "")))
    elif with_retry and plain:
        problems += 1
        lines.append("%s: MISMATCH retry group not present in every layer: %d layer(s) have %d "
                     "groups (%s), %d have %d (%s)"
                     % (tag, len(with_retry), sends_n + 1, compact_layers(with_retry),
                        len(plain), sends_n, compact_layers(plain)))
    elif with_retry:
        retry = 1
        lines.append("%s: %d groups/layer = %d sends + 1 retry pass (recognized)"
                     % (tag, sends_n + 1, sends_n))

    groups_n = sends_n + retry
    deficits = []
    for layer in sorted(got):
        for si, s in enumerate(seg[layer]):
            if len(s) != chunks:
                deficits.append((layer, si, len(s)))
    # the victim of the never-flushed tail is the record the engine writes LAST in the file:
    # the final chunk of the final GROUP of the stage's last layer (prefill runs layers ascending
    # inside each chunk, chunks sequential within a send). Key the tolerance on that per-stage
    # chain tail; any other single-slot deficit is a mid-file hole and stays a MISMATCH.
    tail_layer = max(expected_layers)
    if (not missing and not extra and problems == 0 and len(deficits) == 1
            and deficits[0][0] == tail_layer
            and deficits[0][1] == groups_n - 1 and deficits[0][2] == chunks - 1):
        tolerated = 1
        lines.append("%s: TOLERATED tail: layer %d group %d has %d/%d chunks - final buffered record "
                     "lost or partial at the file tail (the engine never flushes); reported, not "
                     "a count failure" % (tag, deficits[0][0], deficits[0][1] + 1, deficits[0][2], chunks))
    else:
        for layer, si, ln in deficits:
            problems += 1
            lines.append("%s: MISMATCH layer %d group %d: %d chunks, expected %d"
                         % (tag, layer, si + 1, ln, chunks))
    return problems, tolerated, retry


def digest_table(segments_by_stage, n_sends):
    """Step 3. {(layer, chunk0): {send0: (ids_sha, weights_sha)}} merged across stages."""
    table = {}
    for seg in segments_by_stage:
        for layer, sends in seg.items():
            for si in range(min(n_sends, len(sends))):
                for ci, r in enumerate(sends[si]):
                    table.setdefault((layer, ci), {})[si] = (r.ids_sha, r.weights_sha)
    return table


def first_divergences(table, n_sends, chunks, layers, complete_keys):
    """Step 4a. Per send pair, chunk-major walk (chunk 1 layer by layer, then
    chunk 2 ...): first (chunk0, layer, field) difference or None. Only keys in
    complete_keys (every declared send present) are walked - an incomplete key
    must never read as "identical" through a skip (oracle F4)."""
    pairs = []
    for a in range(n_sends):
        for b in range(a + 1, n_sends):
            first = None
            for ci in range(chunks):
                for layer in layers:
                    if (layer, ci) not in complete_keys:
                        continue
                    ent = table[(layer, ci)]
                    if ent[a][0] != ent[b][0]:
                        first = (ci, layer, "ids")
                        break
                    if ent[a][1] != ent[b][1]:
                        first = (ci, layer, "weights")
                        break
                if first:
                    break
            pairs.append(((a, b), first))
    return pairs


def ids_grouping(table, n_sends, chunks, layers, complete_keys):
    """Step 4b. Per (layer, chunk) cluster sends by ids digest, over COMPLETE keys
    only (oracle F4: an incomplete key must not count as "identical"). Returns
    the split keys [(layer, chunk0, [groups of send0, ...], weights_also_split)]
    in walk order, plus the count of complete keys where all sends' ids match."""
    split_keys = []
    identical = 0
    for ci in range(chunks):
        for layer in layers:
            if (layer, ci) not in complete_keys:
                continue
            ent = table[(layer, ci)]
            groups = {}
            wgroups = {}
            for si in range(n_sends):
                if si in ent:
                    groups.setdefault(ent[si][0], []).append(si)
                    wgroups.setdefault(ent[si][1], []).append(si)
            if len(groups) > 1:
                split_keys.append((layer, ci, sorted(groups.values(), key=lambda g: g[0]),
                                   len(wgroups) > 1))
            else:
                identical += 1
    return split_keys, identical


META_RE = re.compile(r"req[^/]*\.meta\.json$")

def load_reply_shas(records_dirs, source_counts=None):
    """Step 5. Two record layouts are read, ADDITIVELY:

    (a) ab9_driver.py leg records (<arm>-<leg>.json at the top level of a
        --records dir; each carries the request bodies in requests[] with
        per-body response_sha256 - one driver call = two identical bodies).
        This path is unchanged.
    (b) the window runner's per-request sidecars <records_dir>/**/req*.meta.json
        (SUBDIRECTORIES such as run1/ included), each carrying
        {arm, leg, index, response_sha256}. The 2026-12-04 rehearsal wrote its
        reply shas only here, which is why the parser reported "0 reply shas"
        against a records dir that had them.

    A meta sidecar takes the ts of the leg JSON in its own directory when there
    is exactly one (the driver writes both per call); otherwise 0. Chronological
    order (ts, file, request index) == send order, as before. Exact duplicates
    (the same arm/leg/index/sha reached through both layouts) are counted once.
    A file with no response_sha256, or one that will not parse, is a WARNING -
    never a crash. source_counts, when given, is filled in place with
    {'leg-json': n, 'meta-json': n} for the count line.
    Returns ([(arm, leg, index, sha)], warnings) - the shape is unchanged.

    ASSUMPTIONS (oracle F2, 2026-12-04; stated, not enforced): the dedupe key
    (arm, leg, index, sha) collapses two sends that agree on all four fields -
    so identical sends are counted ONCE when the same arm name recurs across
    --records dirs (different arms or a differing sha survive as separate
    entries, and a count that mismatches the dump's sends still prints its NOTE).
    Ordering is (ts, path, index): path dominates index, valid because the
    window runner's per-run directories (run1/, run2/) sort req0 < req1 within
    each dir and run1/ < run2/ across dirs; a layout that interleaves request
    bodies across dirs would need the ts to separate them."""
    warnings = []
    entries = []          # (ts, path, arm, leg, index, sha, source)
    counts = {"leg-json": 0, "meta-json": 0}
    for d in records_dirs:
        if not os.path.isdir(d):
            warnings.append("records dir missing: %s" % d)
            continue
        # (a) ab9_driver leg records: top level only, exactly as before
        try:
            names = sorted(os.listdir(d))
        except OSError as exc:
            # an unreadable --records DIR is the last escape of the R1 class: without this
            # the raw OSError leaves load_reply_shas and exits rc=1 with a traceback (oracle
            # R1 verdict 2026-12-04, journal f7bd18d66f)
            raise UsageError("cannot read the --records dir %s: %s" % (d, exc))
        for name in names:
            if not name.endswith(".json") or name.endswith(".meta.json"):
                continue
            path = os.path.join(d, name)
            try:
                with open(path) as fh:
                    rec = json.load(fh)
            except (ValueError, OSError) as exc:
                warnings.append("unreadable record %s: %s" % (path, exc))
                continue
            if not isinstance(rec, dict) or "requests" not in rec:
                continue                              # sidecar or non-leg JSON
            for req in sorted(rec.get("requests", []), key=lambda r: r.get("index", 0)):
                entries.append((rec.get("ts", 0), path, rec.get("arm", "?"), rec.get("leg", "?"),
                                req.get("index", 0), req.get("response_sha256"), "leg-json"))
        # (b) per-request sidecars, subdirectories included
        for dirpath, _dirnames, filenames in os.walk(d):
            metas = sorted(n for n in filenames if META_RE.search(n))
            if not metas:
                continue
            siblings = [n for n in sorted(filenames)
                        if n.endswith(".json") and not META_RE.search(n)]
            dir_ts = None
            if len(siblings) == 1:
                try:
                    with open(os.path.join(dirpath, siblings[0])) as fh:
                        sib = json.load(fh)
                    if isinstance(sib, dict):
                        dir_ts = sib.get("ts", 0)
                except (ValueError, OSError) as exc:
                    warnings.append("unreadable record %s: %s"
                                    % (os.path.join(dirpath, siblings[0]), exc))
            for name in metas:
                path = os.path.join(dirpath, name)
                try:
                    with open(path) as fh:
                        rec = json.load(fh)
                except (ValueError, OSError) as exc:
                    warnings.append("unreadable record %s: %s" % (path, exc))
                    continue
                if not isinstance(rec, dict):
                    warnings.append("record is not a JSON object: %s" % path)
                    continue
                sha = rec.get("response_sha256")
                if not sha:
                    warnings.append("no response_sha256 in %s" % path)
                    continue
                entries.append((dir_ts if dir_ts is not None else 0, path,
                                rec.get("arm", "?"), rec.get("leg", "?"),
                                rec.get("index", 0), sha, "meta-json"))
    seen = set()
    unique = []
    for e in entries:
        key = (e[2], e[3], e[4], e[5])          # arm, leg, index, sha
        if key in seen:
            continue
        seen.add(key)
        unique.append(e)
    unique.sort(key=lambda e: (e[0], e[1], e[4]))
    for e in unique:
        counts[e[6]] += 1
    if source_counts is not None:
        source_counts.update(counts)
    return [(arm, leg, idx, sha)
            for (_ts, _p, arm, leg, idx, sha, _src) in unique], warnings


def main(argv=None):
    ap = Parser(description="W6 ids-dump parser + comparison "
                            "(window package s5 steps 1-5; .{stage_lb_} naming)")
    ap.add_argument("feat", help="the STRATA_DBG_FEAT path; stage files are {feat}.<first-layer> "
                                 "(discovered by glob, e.g. .0 and .30)")
    ap.add_argument("--layers", type=int, default=48, help="total MoE layers (default 48)")
    ap.add_argument("--chunks", type=int, default=8, help="chunks per send per layer (default 8)")
    ap.add_argument("--sends", type=int, default=8, help="sends per stage file (default 8)")
    ap.add_argument("--topk", type=int, default=10,
                    help="route topk K = the served model's n_expert_used (engine truth: "
                         "src/program/generate.cpp:5585 'int64_t K = g.n_expert_used'; 10 for "
                         "this model, so the default 10 matches the production path). A wrong K "
                         "shifts every record stride and reads a clean dump as TORN at record 2; "
                         "the synthetic fixtures are written at K=16 and pass --topk 16")
    ap.add_argument("--router-input-elems", type=int, default=0, metavar="N",
                    help="elements per router-input row (bf16): needed only if a record has "
                         "has_router_input=1; the payload is skipped, not digested (default 0 = refuse)")
    ap.add_argument("--max-t", type=int, default=1 << 24, help="plausibility cap on record T")
    ap.add_argument("--stages", metavar="0,30",
                    help="explicit comma-separated stage suffixes (bypasses the glob; for testing)")
    ap.add_argument("--records", action="append", default=[], metavar="DIR",
                    help="dir of ab9_driver.py leg records for the reply shas (repeatable)")
    ap.add_argument("--digest-out", metavar="PATH", help="optional TSV manifest of every digest")
    args = ap.parse_args(argv)
    if args.topk <= 0:
        print("--topk %d is not a route topk: K must be positive (K = the served model's "
              "n_expert_used, 10 for this model). A non-positive K would make the stride negative "
              "or zero and read a clean dump as a corrupt header - a usage error, NOT a torn dump."
              % args.topk)
        print("\nRESULT: USAGE (bad --topk; this is NOT a torn dump)")
        return EXIT_USAGE

    print("== ids-dump parse + comparison ==")
    print("feat path : %s" % args.feat)
    print("shape     : layers=%d chunks=%d sends=%d topk=%d" % (args.layers, args.chunks, args.sends, args.topk))

    rc = EXIT_OK
    try:
        stage_files = discover_stage_files(args.feat, args.stages)
    except OSError as exc:
        # a nonexistent/unreadable dump DIRECTORY is an invocation error, not a torn
        # dump: without this the raw OSError escapes as rc=1 with a traceback, which
        # is outside the documented 0/2/3/4 set (oracle R1, 2026-12-04)
        print("cannot read the dump directory: %s" % exc)
        print("\nRESULT: USAGE (unreadable dump path; this is NOT a torn dump)")
        return EXIT_USAGE
    except ParseError as exc:
        print("PARSE FAILURE: %s" % exc)
        print("\nRESULT: TORN (no stage files)")
        return EXIT_PARSE

    # derived stage layer ranges: .N holds N..(next suffix - 1), last holds ..layers-1
    stage_ranges = {}
    for i, (first, path) in enumerate(stage_files):
        hi = (stage_files[i + 1][0] if i + 1 < len(stage_files) else args.layers) - 1
        stage_ranges[first] = (first, hi)
    print("stages    : " + "; ".join(".%d -> layers %d-%d (%s)"
                                     % (f, lo, hi, os.path.basename(p))
                                     for (f, p), (lo, hi) in zip(stage_files,
                                                                 (stage_ranges[f] for f, _ in stage_files))))

    segments = {}          # first_layer -> seg
    # ---- SECTION 1: PARSE (per-stage files first; chain check) ----
    print("\n== [1] PARSE (each stage file alone; pos chain pos -> pos + T; truncated LAST "
          "record tolerated, broken chain mid-file = TORN) ==")
    for first, path in stage_files:
        if not os.path.exists(path):
            print("stage .%d (%s): MISSING -> TORN" % (first, path))
            print("\nRESULT: TORN (missing stage file)")
            return EXIT_PARSE
        try:
            recs, tail = parse_stage_file(path, args)
        except UsageError as exc:
            print("stage .%d: %s" % (first, exc))
            print("\nRESULT: USAGE (router-input records present: STRATA_DBG_FEAT_LAYERS mis-set, "
                  "expected -1; this is NOT a torn dump)")
            return EXIT_USAGE
        except ParseError as exc:
            print("stage .%d: %s -> TORN" % (first, exc))
            print("\nRESULT: TORN")
            return EXIT_PARSE
        except OSError as exc:
            # an unreadable stage FILE (permissions, I/O error) is the same class as an
            # unreadable directory: an invocation/environment error, never a torn dump
            print("stage .%d: cannot read %s: %s" % (first, path, exc))
            print("\nRESULT: USAGE (unreadable stage file; this is NOT a torn dump)")
            return EXIT_USAGE
        seg, torn = chain_check(recs, args.chunks)
        try:
            nbytes = os.path.getsize(path)
        except OSError:
            nbytes = -1                      # parsed fine; a stat race must not turn this into rc=1
        print("stage .%d (%s): %d records parsed, %d bytes: %s"
              % (first, path, len(recs), nbytes,
                 "torn" if torn else "CHAIN OK"))
        if tail:
            print("stage .%d: %s" % (first, tail))
        if torn:
            for t in torn[:16]:
                print("stage .%d: TORN: %s" % (first, t))
            if len(torn) > 16:
                print("stage .%d: ... %d more broken chains" % (first, len(torn) - 16))
            print("\nRESULT: TORN (broken chain mid-file)")
            return EXIT_PARSE
        segments[first] = seg

    # ---- SECTION 2: SEGMENT (counts; mismatches REPORTED, never skipped) ----
    print("\n== [2] SEGMENT (sends = consecutive stride groups of chunks records per layer in file "
          "order, pos monotonic - posl never resets; expected counts asserted) ==")
    mismatches = 0
    tail_tolerated_total = 0
    stage_retry = {}
    for first, _path in stage_files:
        lo, hi = stage_ranges[first]
        expected = set(range(lo, hi + 1))
        lines = []
        m, tol, retry = count_report(segments[first], expected, args.chunks, args.sends,
                                     "stage .%d" % first, lines)
        for line in lines:
            print(line)
        got = sum(len(c) for s in segments[first].values() for c in s)
        want = len(expected) * args.chunks * (args.sends + retry)
        print("stage .%d: layers %d records %d (expected %d = %d x %d chunks x %d group(s)%s): %s"
              % (first, len(expected), got, want, len(expected), args.chunks, args.sends + retry,
                 ", %d tolerated tail" % tol if tol else "",
                 "OK" if got + tol == want and m == 0 else "MISMATCH (%d finding(s))" % m))
        mismatches += m
        tail_tolerated_total += tol
        stage_retry[first] = retry
    # THE RETRY IS UNIFORM ACROSS STAGES OR ABSENT (oracle ruling 2026-12-04): the hook runs in
    # every stage of the same boot, so one stage dumping a retry and another not means the
    # per-stage dump state disagreed - a MISMATCH, never a silent single-stage pass.
    if len(set(stage_retry.values())) > 1:
        mismatches += 1
        print("MISMATCH retry group present in some stage files but not others: %s"
              " (a retry must be uniform across stages or absent everywhere)"
              % ", ".join("stage .%d: %s" % (f, "1 retry" if r else "no retry")
                          for f, r in sorted(stage_retry.items())))
    retry = 1 if (stage_retry and all(stage_retry.values())) else 0
    if mismatches:
        rc = max(rc, EXIT_COUNT)

    # 3a: the comparison covers the first `sends` groups only - SAY so, and never shrink
    # silently: n_sends is args.sends exactly, and a stage holding fewer groups was already a
    # count MISMATCH above (it cannot reach here with rc 0).
    if retry:
        print("comparison over the first %d groups per layer; the trailing retry group is excluded"
              % args.sends)
    n_sends = args.sends
    # NO ASSERTION HERE (oracle follow-up, nit): `assert n_sends == args.sends` was vacuous - n_sends
    # was assigned args.sends on the line above, so it could never fire. A stage holding FEWER groups
    # is already reported as a count MISMATCH above (exit 3); an AssertionError would instead escape
    # as rc 1, outside the documented 0/2/3/4 set. The declared count stays the authority: a short
    # stage is COUNTED, never silently absorbed.
    send_counts = {f: max((len(s) for s in seg.values()), default=0) for f, seg in segments.items()}
    short = {f: c for f, c in send_counts.items() if c < n_sends}
    if short:
        print("NOTE: a stage holds fewer than %d groups %s; those (layer,chunk) keys stay "
              "incomplete and are excluded from the comparison (never read as identical)"
              % (n_sends, short))
    all_layers = list(range(args.layers))

    # ---- SECTION 3: DIGESTS ----
    print("\n== [3] DIGESTS (sha256 of ids bytes + sha256 of weights bytes per send/layer/chunk) ==")
    table = digest_table(segments.values(), n_sends)
    # oracle F4: a key whose records are missing a whole send must never be read
    # as "identical" - sections 3-4 speak only about keys where every compared
    # send is present.
    complete_keys = {k for k, ent in table.items() if all(si in ent for si in range(n_sends))}
    incomplete_keys = sorted(k for k in table if k not in complete_keys)
    if not incomplete_keys:
        print("digest pairs computed: %d (layer,chunk) keys x %d sends = %d ids + %d weights digests"
              % (len(table), n_sends, len(table) * n_sends, len(table) * n_sends))
    else:
        print("digest pairs computed: %d complete (layer,chunk) keys x %d sends = %d ids + %d weights "
              "digests; %d keys incomplete (missing a send), excluded from the comparison below"
              % (len(complete_keys), n_sends, len(complete_keys) * n_sends,
                 len(complete_keys) * n_sends, len(incomplete_keys)))
    if tail_tolerated_total:
        print("note: %d tolerated tail record(s) are absent from the digests and from the comparison "
              "(the engine never flushes the last record)" % tail_tolerated_total)
    if args.digest_out:
        try:
            fh = open(args.digest_out, "w")
        except OSError as exc:
            # an unwritable --digest-out path is the second escape of the R1 class: the raw
            # OSError would exit rc=1 with a traceback (oracle R1 verdict 2026-12-04)
            print("cannot write the digest manifest %s: %s" % (args.digest_out, exc))
            print("\nRESULT: USAGE (unwritable --digest-out; this is NOT a torn dump)")
            return EXIT_USAGE
        with fh:
            fh.write("layer\tchunk\tsend\tids_sha256\tweights_sha256\n")
            for (layer, ci) in sorted(table):
                for si in sorted(table[(layer, ci)]):
                    i, w = table[(layer, ci)][si]
                    fh.write("%d\t%d\t%d\t%s\t%s\n" % (layer, ci + 1, si + 1, i, w))
        print("digest manifest written: %s" % args.digest_out)

    # ---- SECTION 4: DIVERGENCE (divergence is a RESULT, not an error) ----
    print("\n== [4] FIRST DIVERGENCE (per send-pair; walk chunk 1 layer by layer, then chunk 2; "
          "then ids grouping) ==")
    pairs = first_divergences(table, n_sends, args.chunks, all_layers, complete_keys)
    for (a, b), first in pairs:
        if first:
            ci, layer, field = first
            print("pair s%d-s%d: first difference at chunk %d layer %d : %s"
                  % (a + 1, b + 1, ci + 1, layer, field))
        elif incomplete_keys:
            print("pair s%d-s%d: identical over %d of %d keys (%d missing a send)"
                  % (a + 1, b + 1, len(complete_keys), args.layers * args.chunks,
                     len(incomplete_keys)))
        else:
            print("pair s%d-s%d: identical (all %d layers x %d chunks)"
                  % (a + 1, b + 1, args.layers, args.chunks))
    split_keys, identical = ids_grouping(table, n_sends, args.chunks, all_layers, complete_keys)
    if incomplete_keys:
        print("ids grouping per (layer, chunk): %d keys identical across all %d sends, %d keys split "
              "(%d incomplete keys with a missing send excluded)"
              % (identical, n_sends, len(split_keys), len(incomplete_keys)))
    else:
        print("ids grouping per (layer, chunk): %d keys identical across all %d sends, %d keys split:"
              % (identical, n_sends, len(split_keys)))
    for layer, ci, groups, wsplit in split_keys[:64]:
        gs = " | ".join("{" + ",".join("s%d" % (si + 1) for si in g) + "}" for g in groups)
        print("  chunk %d layer %2d ids -> %s   (weights: %s)"
              % (ci + 1, layer, gs, "also split" if wsplit else "all sends equal"))
    if len(split_keys) > 64:
        print("  ... %d more split keys suppressed" % (len(split_keys) - 64))

    # ---- SECTION 4b: RETRY PASS (oracle ruling 3c: MARK THE PASS THAT PRODUCED THE REPLY) ----
    # The trailing retry group is the engine's RE-RUN of the last send after pass 1 produced
    # non-finite logits, and it is the pass whose tokens became the reply. Comparing it against
    # s1..s7 answers the question the section-4 cone cannot: does the pass that actually replied
    # diverge from the clean sends, and by how much. Without this section the next window would
    # again read a cone that did not produce the reply (2026-12-04, journal f7bd18d66f).
    #
    # ATTRIBUTION CROSS-CHECK (oracle follow-up D4): this attribution to the LAST send is
    # POSITIONAL - the dump alone cannot say WHICH send retried, only that the trailing group is
    # one extra pass. analyze_withinboot.py names the retried send from the driver counters. IF
    # THE TWO NAMES DISAGREE THE WINDOW IS VOID: the retry then sat mid-file, which neither tool
    # can detect on its own. Compare the two before trusting a window.
    retry_split = []
    if retry:
        print("\n== [4b] RETRY PASS (the trailing group of each layer; the pass that produced the reply) ==")
        rt = digest_table(segments.values(), n_sends + 1)
        # only keys where the retry group is COMPLETE in every stage that holds them
        rt_complete = {k for k, ent in rt.items() if all(si in ent for si in range(n_sends + 1))}
        # THE RETRY GROUP IS SEND INDEX n_sends; the send that was retried is index n_sends-1 and
        # its group 1 is the FAILED pass. Those two comparisons answer DIFFERENT questions and must
        # not be merged into one number:
        #   retry vs the CLEAN sends (0..n_sends-2) = the cone that produced the reply, comparable
        #     to the section-4 cone because both sides are a single prefill of the same prompt;
        #   retry vs the FAILED pass (n_sends-1) = two INDEPENDENT prefill draws of one prompt, so
        #     its key count is a race-reproducibility figure, not the reply's divergence cone.
        # Printing the union (the first cut of this section) reported 158 keys here where the reply
        # cone is 62, and listed the FAILED pass's chunk 3 layer 24 keys first - the exact misread
        # the oracle corrected (journal f7bd18d66f).
        retry_failed_split = []
        clean_n = max(n_sends - 1, 0)
        for ci in range(args.chunks):
            for layer in all_layers:
                if (layer, ci) not in rt_complete:
                    continue
                ent = rt[(layer, ci)]
                retry_sha = ent[n_sends][0]
                differs = [si for si in range(clean_n) if ent[si][0] != retry_sha]
                if differs:
                    retry_split.append((layer, ci, differs))
                if n_sends >= 1 and ent[n_sends - 1][0] != retry_sha:
                    retry_failed_split.append((layer, ci))
        if retry_split:
            print("the retry pass DIFFERS from %d of %d clean send(s) on %d (layer,chunk) key(s)"
                  % (len({si for _l, _c, d in retry_split for si in d}), clean_n, len(retry_split)))
            print("  (this is the cone that produced the reply; section 4's cone above is the FAILED pass 1)")
            for layer, ci, differs in retry_split[:16]:
                print("  chunk %d layer %2d retry != %s"
                      % (ci + 1, layer, ",".join("s%d" % (si + 1) for si in differs)))
            if len(retry_split) > 16:
                print("  ... %d more retry-cone keys suppressed" % (len(retry_split) - 16))
        elif clean_n:
            print("the retry pass is ids-IDENTICAL to all %d clean send(s) on every complete key"
                  % clean_n)
            print("  (a retry with identical ids means the non-finite logits did not come from routing)")
        if n_sends >= 1:
            print("  retry vs s%d's FAILED pass 1: %d key(s) differ - two INDEPENDENT prefill draws"
                  " of the same prompt, so this is a race-reproducibility figure, NOT the reply cone"
                  % (n_sends, len(retry_failed_split)))

    # ---- SECTION 5: REPLY SHAS beside the ids result ----
    print("\n== [5] REPLY SHAS beside the ids result (never instead of them) ==")
    if not args.records:
        print("no --records dir given: reply shas NOT read (the ids result must not stand alone)")
    else:
        src_counts = {}
        try:
            replies, warns = load_reply_shas(args.records, src_counts)
        except UsageError as exc:
            print(str(exc))
            print("\nRESULT: USAGE (unreadable --records dir; this is NOT a torn dump)")
            return EXIT_USAGE
        for w in warns:
            print("WARN: %s" % w)
        src_note = ""
        if src_counts.get("leg-json") or src_counts.get("meta-json"):
            src_note = " (%d leg-json, %d meta-json)" % (src_counts.get("leg-json", 0),
                                                         src_counts.get("meta-json", 0))
        if len(replies) != n_sends:
            print("NOTE: %d reply shas%s in the driver records vs %d sends in the dump "
                  "(reported, not skipped)" % (len(replies), src_note, n_sends))
        else:
            print("%d reply shas%s in the driver records, matching the %d sends in the dump"
                  % (len(replies), src_note, n_sends))
        print("%-6s %-10s %-6s %s" % ("send", "arm", "body", "reply_sha256"))
        for i, (arm, leg, idx, sha) in enumerate(replies):
            print("s%-5d %-10s %-6s %s" % (i + 1, arm, idx, sha))
        # ATTRIBUTION CROSS-CHECK (oracle follow-up D4): this NOTE names the LAST send, because the
        # dump's retry group is POSITIONAL - it cannot say which send retried. analyze_withinboot.py
        # names the send it saw retry from the driver counters. IF THE TWO NAMES DISAGREE THE WINDOW
        # IS VOID: the retry then sat mid-file, which neither tool can detect on its own.
        if retry:
            print("NOTE: s%d has 2 passes - the driver's reply sha is the LAST pass's, i.e. the "
                  "RETRY pass, whose ids cone is section [4b]; the section [4] cone above is the "
                  "FAILED pass 1" % n_sends)
        if split_keys and replies:
            layer0, ci0, groups0, _ = split_keys[0]
            print("first split key (chunk %d layer %d) - ids groups with the reply sha beside each send:"
                  % (ci0 + 1, layer0))
            for gi, g in enumerate(groups0):
                for si in g:
                    sha = replies[si][3] if si < len(replies) else "(no record)"
                    print("  group %d: s%-2d reply %s" % (gi + 1, si + 1, sha))

    print("\nRESULT: %s (exit %d)"
          % ("OK - clean parse" if rc == EXIT_OK else "clean parse WITH expected-count mismatch(es)", rc))
    return rc


if __name__ == "__main__":
    sys.exit(main())
