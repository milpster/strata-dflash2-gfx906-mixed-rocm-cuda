#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_synthetic_fixtures.py - synthetic STRATA_DBG_FEAT ids-dump fixtures for
parse_and_compare_ids.py (W6). Deterministic, no engine, no GPU.

Per-stage naming is the REALISTIC {feat_path}.{stage_lb_}: on the 48-layer /
layer_split-30 shape the stage files are feat.bin.0 (layers 0-29) and
feat.bin.30 (layers 30-47).

POS SEMANTICS (oracle repair round, engine-accurate): posl[64] is a
function-static (prefill.cpp:5060), posl[l & 63] += T runs at :5078-5079 and
NOTHING ever resets it - pos is a PER-LAYER RUNNING OFFSET, MONOTONIC across
sends AND chunks for the whole file. The generator mirrors that: within a layer
the chain pos -> pos + T holds continuously across the whole file and a send
boundary is NOT visible in pos (the parser segments by stride instead).
Write order per stage file: send, chunk, layer ascending (same file order the
engine produces).

Record layout per candidate-fix-design-2026-12-04.md (prefill.cpp:5061-5064):
4 x int32 little-endian header {layer, pos, T, has_router_input}, then T*K u16
ids, then T*K u16 weights; when has_router_input=1 additionally T*N u16
router-input elements after the weights (N = --router-input-elems at parse).

K HERE IS THE FIXTURE'S PARAMETER, NOT ENGINE TRUTH. The generator defaults to
K = 16 (keeping the committed fixtures byte-identical) and the parser's --topk
default is now 10 (the engine's routing topk = n_expert_used for this model,
generate.cpp:5585). Every case except case_kmismatch is written at the K it is
parsed at, so it self-agrees BY CONSTRUCTION and can never catch a K mismatch -
which is why all seven original cases passed while the real dump was misassumed
at 16 and read as a false TORN at record 2 (2026-12-04). case_kmismatch is the
one closed-loop breaker: written at K=10, parsed at --topk 16, it MUST fail loud
(exit 2 TORN). Do not read a green fixture run as K validation of a real dump.

Documented invocations (run from the case dir; every one passes --topk 16
explicitly because the fixtures are WRITTEN at 16):
  case_match     feat.bin --sends 2 --chunks 2 --topk 16                  rc=0
  case_diverge   feat.bin --sends 4 --chunks 2 --records records/ --topk 16 rc=0
  case_torn      feat.bin --sends 2 --chunks 2 --topk 16                  rc=2
  case_trunc_tail feat.bin --sends 2 --chunks 2 --topk 16                 rc=0
  case_monotonic feat.bin --sends 2 --chunks 4 --topk 16                  rc=0
  case_router    feat.bin --sends 2 --chunks 2 --router-input-elems 8 --topk 16 rc=0
  case_router    feat.bin --sends 2 --chunks 2 --topk 16                  rc=4 (USAGE)
  case_hole      feat.bin --sends 2 --chunks 2 --topk 16                  rc=3
  case_kmismatch feat.bin --sends 2 --chunks 2 --topk 16                  rc=2 (TORN - written at K=10)
  case_retry     feat.bin --sends 2 --chunks 2 --topk 16                  rc=0 (retry recognized)
  case_retry_twice feat.bin --sends 2 --chunks 2 --topk 16                rc=3
  case_retry_partial feat.bin --sends 2 --chunks 2 --topk 16              rc=3
  case_retry_mixed feat.bin --sends 2 --chunks 2 --topk 16                rc=3
  case_retry_one_stage feat.bin --sends 2 --chunks 2 --topk 16            rc=3

Cases (shape per case: 48 layers; chunks/sends on the parser command line):
  case_match        sends=2 byte-identical pair -> clean, exit 0
  case_diverge      sends=4: s4 ids differ (chunk 1, L17); s2 weights-only differ
                    (chunk 2, L33); records/ = ab9_driver-shaped leg JSONs with
                    the four reply shas -> clean, exit 0
  case_torn         (chunk 2, L12) of send 1 written 999 rows past its chain
                    (mid-file gap, tail intact) -> TORN, exit 2
  case_trunc_tail   feat.bin.0 final record MISSING, feat.bin.30 final record
                    TRUNCATED mid-payload -> tail tolerated, exit 0
  case_monotonic    engine-accurate running pos, 4 chunks T=[3,5,2,7], sends=2,
                    matching pair - proves the STRIDE segmentation gives correct
                    send counts while pos never returns -> clean, exit 0
  case_router       has_router_input=1 (N=8); s2's router-input bytes differ at
                    (chunk 2, L17) while ids+weights are IDENTICAL -> with
                    --router-input-elems 8 digests must still match (weights
                    digest must not be contaminated by the router payload),
                    clean, exit 0; WITHOUT the flag the parser must exit 4 USAGE.
  case_hole         match pair with a WHOLE-SEND loss: send 2 (index 1) of layer
                    12 missing BOTH chunks -> count MISMATCH exit 3, and sections
                    3-4 must print the incomplete-keys form (oracle F4), never
                    "identical (all N layers x C chunks)".
  case_kmismatch    THE CLOSED-LOOP BREAKER: written at K=10 (k=10), parsed with
                    --topk 16 -> the stride is wrong and the parse MUST fail loud
                    (rc=2 TORN). Proves the suite can catch a K mismatch, which
                    every self-agreeing case cannot.

  THE RETRY PASS FAMILY (oracle ruling 2026-12-04, journal f7bd18d66f). A retry is
  the engine RE-RUNNING a send whose pass 1 produced NON-FINITE LOGITS; the hook
  dumps that re-prefill as ONE EXTRA TRAILING group. posl never resets, so pos stays
  monotonic across it and the chain cannot see it - the parser counts groups. Only a
  TRAILING group is detectable from the dump; a mid-insert is a wall of divergences,
  not a clean signal (the cross-check is the elog). The term is "retry", never "wrap".
  case_retry       2 sends + ONE trailing complete retry group, uniform in every
                    layer of every stage, retry ids DIFFER from s2 (mutate byte 7)
                    -> rc 0, "3 groups/layer = 2 sends + 1 retry pass (recognized)",
                    section [4b] shows the retry diverging while section 4 keeps
                    s2 as pass 1.
  case_retry_twice TWO trailing retry groups -> rc 3 (only ONE retry is legitimate).
  case_retry_partial the retry group is short its LAST chunk -> rc 3. A partial retry
                    is NOT a tolerable tail: the tolerance covers only the file's
                    final buffered record of a COMPLETE group.
  case_retry_mixed the retry group in every layer but L5 of .0 -> rc 3 "retry group
                    not present in every layer".
  case_retry_one_stage the retry in .0 but not .30 -> rc 3 "present in some stage
                    files but not others" (the hook runs in every stage of one boot).
"""

import hashlib
import json
import os
import struct

K = 16          # the DEFAULT fixture K: every committed fixture is written at 16
CHUNK_T = [3, 5]
STAGES = [(0, list(range(0, 30))), (30, list(range(30, 48)))]
OUT = os.path.dirname(os.path.abspath(__file__))


def u16_bytes(seed, n):
    """Deterministic pseudo-random u16 payload (n = T*K values)."""
    out = bytearray()
    x = int.from_bytes(hashlib.sha256(seed.encode()).digest()[:8], "little")
    while len(out) < 2 * n:
        x = (1103515245 * x + 12345) & 0xFFFFFFFF
        out += struct.pack("<H", x & 0xFFFF)
    return bytes(out[:2 * n])


def mutate(buf, idx):
    b = bytearray(buf)
    b[idx] ^= 0xA5
    return bytes(b)


def build_stage(path, stage_layers, sends, mutations=None, torn=None,
                chunk_t=CHUNK_T, router_elems=0, router_muts=None, drop=None, k=None,
                retry=0, retry_layers=None, retry_drop=None, retry_mut=None):
    """Engine-accurate writer.

    pos is the per-layer RUNNING offset posl[l & 63]: it advances by T with
    every record of that layer and is NEVER reset - monotonic across sends and
    chunks for the whole file. torn=(send, chunk, layer): that one record is
    written 999 rows past its chain (a mid-file gap; posl continues from the
    written value so exactly ONE chain break fires). mutations:
    {(send, layer, chunk, 'ids'|'weights')}; router_muts: {(send, layer, chunk)};
    drop: {(send, layer, chunk)} records whose BYTES never reach disk (a
    whole-send loss - posl still advances exactly as the engine's would).
    k: the routing topk this file is WRITTEN at (default K=16, which keeps every
    committed fixture byte-identical). A case written at a k the parser is NOT
    given must fail loud - see case_kmismatch."""
    k = K if k is None else k
    mutations = mutations or set()
    router_muts = router_muts or set()
    drop = drop or set()
    retry_layers = set(stage_layers) if retry_layers is None else set(retry_layers)
    retry_drop = retry_drop or set()
    posl = {}

    def write_group(f, s, layers, tag):
        """One group = every layer once, chunk-major (the engine's write order)."""
        for ci, t in enumerate(chunk_t):
            for l in layers:
                pos = posl.get(l, 0)
                if torn and (s, ci, l) == torn:
                    pos += 999                      # skip rows: mid-file gap
                posl[l] = pos + t                   # the engine's posl[l] += T
                if (s, l, ci) in drop or (tag == "retry" and ci in retry_drop):
                    continue                        # lost record: bytes never on disk
                ids = u16_bytes("ids-%d-%d" % (l, ci), t * k)
                wt = u16_bytes("wt-%d-%d" % (l, ci), t * k)
                if (s, l, ci, "ids") in mutations:
                    ids = mutate(ids, 3)
                if (s, l, ci, "weights") in mutations:
                    wt = mutate(wt, 5)
                if tag == "retry" and retry_mut:
                    ids = mutate(ids, 7)            # the retry pass routes differently
                rec = struct.pack("<4i", l, pos, t, 1 if router_elems else 0) + ids + wt
                if router_elems:
                    ri = u16_bytes("ri-%d-%d" % (l, ci), t * router_elems)
                    if (s, l, ci) in router_muts:
                        ri = mutate(ri, 1)          # router bytes only
                    rec += ri
                f.write(rec)

    with open(path, "wb") as f:
        for s in range(sends):
            write_group(f, s, stage_layers, "send")
        # THE RETRY PASS(ES): the engine re-runs a send's prefill when pass 1 produced
        # non-finite logits, and the hook dumps the re-prefill as a TRAILING group. posl
        # keeps advancing (nothing resets it), so the chain stays monotonic across it -
        # which is exactly why the parser cannot see it in the chain and counts instead.
        for ri in range(retry):
            write_group(f, sends + ri, [l for l in stage_layers if l in retry_layers], "retry")


def last_record_size(chunk_t, router_elems=0, k=None):
    t = chunk_t[-1]
    k = K if k is None else k
    return 16 + t * k * 2 * 2 + (t * router_elems * 2 if router_elems else 0)


def write_records(dirname, shas):
    """Two ab9_driver-shaped leg records, 2 request bodies each, ts ordered."""
    os.makedirs(dirname, exist_ok=True)
    for i, pair in enumerate(shas):
        rec = {"arm": "SYN%d" % (i + 1), "leg": "tg", "kind": "tg", "ctx": 663838,
               "ts": 1000.0 + 1000.0 * i,
               "requests": [{"index": j, "wall_s": 260.0 + j, "response_sha256": sha}
                            for j, sha in enumerate(pair)],
               "sha256": pair[-1]}
        with open(os.path.join(dirname, "SYN%d-tg.json" % (i + 1)), "w") as f:
            json.dump(rec, f, indent=1)


def sha_str(s):
    return hashlib.sha256(s.encode()).hexdigest()


def case(name):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    return d


def main():
    # (a) matching pair of sends
    d = case("case_match")
    for lb, layers in STAGES:
        build_stage(os.path.join(d, "feat.bin.%d" % lb), layers, 2)

    # (b) diverging pair(s): ids at (chunk 1, L17) for s4; weights-only at (chunk 2, L33) for s2
    d = case("case_diverge")
    mut = {(3, 17, 0, "ids"), (1, 33, 1, "weights")}
    for lb, layers in STAGES:
        build_stage(os.path.join(d, "feat.bin.%d" % lb), layers, 4, mutations=mut)
    a, b, c = sha_str("reply-A"), sha_str("reply-B"), sha_str("reply-C")
    write_records(os.path.join(d, "records"), [[a, b], [a, c]])  # send order s1,s2,s3,s4

    # (c) torn middle chain: send 1 chunk 2 of layer 12 written 999 rows past its chain
    d = case("case_torn")
    for lb, layers in STAGES:
        build_stage(os.path.join(d, "feat.bin.%d" % lb), layers, 2,
                    torn=None if lb != 0 else (1, 1, 12))

    # (d) truncated tail: .0 final record missing, .30 final record partial
    d = case("case_trunc_tail")
    for lb, layers in STAGES:
        p = os.path.join(d, "feat.bin.%d" % lb)
        build_stage(p, layers, 2)
        size = os.path.getsize(p)
        cut = last_record_size(CHUNK_T) if lb == 0 else last_record_size(CHUNK_T) - 100
        with open(p, "r+b") as f:
            f.truncate(size - cut)

    # (e) monotonic running pos, 4 unequal chunks, matching pair - the stride proof
    d = case("case_monotonic")
    mono_t = [3, 5, 2, 7]
    for lb, layers in STAGES:
        build_stage(os.path.join(d, "feat.bin.%d" % lb), layers, 2, chunk_t=mono_t)

    # (g) whole-send loss: send index 1 of layer 12 missing both chunks
    d = case("case_hole")
    for lb, layers in STAGES:
        build_stage(os.path.join(d, "feat.bin.%d" % lb), layers, 2,
                    drop={(1, 12, 0), (1, 12, 1)})

    # (f) router-input present and DIFFERENT between sends; ids+weights identical
    d = case("case_router")
    for lb, layers in STAGES:
        build_stage(os.path.join(d, "feat.bin.%d" % lb), layers, 2, router_elems=8,
                    router_muts={(1, 17, 1)})

    # (h) THE CLOSED-LOOP BREAKER: a file WRITTEN at K=10 and PARSED at --topk 16
    # must fail loud (exit 2 TORN). Every other case is written at the K it is
    # parsed at, so it self-agrees by construction and can never catch a K
    # mismatch - this is the one case that crosses the two.
    d = case("case_kmismatch")
    for lb, layers in STAGES:
        build_stage(os.path.join(d, "feat.bin.%d" % lb), layers, 2, k=10)

    # (i) THE RETRY PASS family (oracle ruling 2026-12-04, journal f7bd18d66f). A retry is
    # the engine's re-run of a send whose pass 1 produced non-finite logits; the hook dumps
    # it as ONE TRAILING group. posl never resets, so the chain cannot see it - the parser
    # counts groups instead.
    #
    # case_retry: 2 sends + ONE trailing complete retry group, uniform in every layer of
    # every stage, and the retry ids DIFFER from s2 (mutate at byte 7) -> rc 0, the
    # "2 sends + 1 retry pass (recognized)" note printed, and section [4b] shows the retry
    # diverging from s2 while section 4 still reports s2 as pass 1.
    d = case("case_retry")
    for lb, layers in STAGES:
        build_stage(os.path.join(d, "feat.bin.%d" % lb), layers, 2, retry=1, retry_mut=True)

    # case_retry_twice: TWO trailing retry groups -> rc 3 (only ONE retry is legitimate).
    d = case("case_retry_twice")
    for lb, layers in STAGES:
        build_stage(os.path.join(d, "feat.bin.%d" % lb), layers, 2, retry=2)

    # case_retry_partial: the retry group is SHORT one chunk (the last chunk of the retry
    # never reaches disk) -> rc 3. A partial retry is not a tolerable tail: the tail
    # tolerance only covers the file's FINAL buffered record of a complete group.
    d = case("case_retry_partial")
    for lb, layers in STAGES:
        build_stage(os.path.join(d, "feat.bin.%d" % lb), layers, 2, retry=1,
                    retry_drop={len(CHUNK_T) - 1})

    # case_retry_mixed: the retry group exists in SOME layers only (all but layer 5 of .0)
    # -> rc 3 "retry group not present in every layer".
    d = case("case_retry_mixed")
    for lb, layers in STAGES:
        rl = layers if lb != 0 else [l for l in layers if l != 5]
        build_stage(os.path.join(d, "feat.bin.%d" % lb), layers, 2, retry=1, retry_layers=rl)

    # case_retry_one_stage: the retry group in .0 but NOT in .30 -> rc 3 "present in some
    # stage files but not others" (the hook runs in every stage of one boot).
    d = case("case_retry_one_stage")
    for lb, layers in STAGES:
        build_stage(os.path.join(d, "feat.bin.%d" % lb), layers, 2,
                    retry=1 if lb == 0 else 0)

    for root, _dirs, files in os.walk(OUT):
        for name in sorted(files):
            p = os.path.join(root, name)
            print("%9d  %s" % (os.path.getsize(p), os.path.relpath(p, OUT)))


if __name__ == "__main__":
    main()
