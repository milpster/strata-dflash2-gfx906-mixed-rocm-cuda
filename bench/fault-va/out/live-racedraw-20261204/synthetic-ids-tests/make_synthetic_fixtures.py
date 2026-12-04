#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_synthetic_fixtures.py - synthetic STRATA_DBG_FEAT ids-dump fixtures for
parse_and_compare_ids.py (W6). Deterministic, no engine, no GPU.

The files use the REALISTIC per-stage naming {feat_path}.{stage_lb_} (the W1
correction): on the 48-layer / layer_split-30 shape the stage files are
feat.bin.0 (layers 0-29) and feat.bin.30 (layers 30-47) - exactly what the
glob ^{feat}.[0-9]+$ must find on the window's files.

Record layout per candidate-fix-design-2026-12-04.md (prefill.cpp:5061-5064):
4 x int32 little-endian header {layer, pos, T, has_router_input}, then T*K u16
ids, then T*K u16 weights; K = 16. Write order per stage file: send, chunk,
layer ascending (chunks sequential within a send, layers ascending within a
chunk) - the same file order the engine produces, so the per-layer pos chain
pos -> pos + T is what the parser must see.

Cases (shape: 48 layers, 2 chunks T=[3,5], sends per case):
  case_match      sends=2, byte-identical pair -> parser: clean, exit 0, no divergence
  case_diverge    sends=4: s4 ids differ at (chunk 1, layer 17); s2 weights-only differ
                  at (chunk 2, layer 33); records/ holds the ab9_driver-shaped leg JSONs
                  with the four reply shas -> parser: clean, exit 0, divergences+grouping
  case_torn       sends=2: layer 12 send 1 chunk 2 written with pos=999 (mid-file gap,
                  NOT a tail) -> parser: TORN, exit 2
  case_trunc_tail sends=2: feat.bin.0 final record MISSING entirely, feat.bin.30 final
                  record TRUNCATED mid-payload -> parser: tail tolerated, exit 0
"""

import hashlib
import json
import os
import struct

K = 16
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


def build_stage(path, stage_layers, sends, mutations, torn):
    """mutations: {(send, layer, chunk0, field)}: field in ('ids','weights').
    torn: (send, layer) or None - that layer's chunk-2 record gets pos=999 (a
    mid-file chain break; the tail stays intact)."""
    with open(path, "wb") as f:
        for s in range(sends):
            for ci, t in enumerate(CHUNK_T):
                pos = sum(CHUNK_T[:ci])
                if torn and s == torn[0] and ci == 1:
                    torn_layer = torn[1]
                else:
                    torn_layer = None
                for l in stage_layers:
                    if l == torn_layer:
                        continue_pos = 999          # break THIS layer's chain only
                    else:
                        continue_pos = pos
                    ids = u16_bytes("ids-%d-%d" % (l, ci), t * K)
                    wt = u16_bytes("wt-%d-%d" % (l, ci), t * K)
                    if (s, l, ci, "ids") in mutations:
                        ids = mutate(ids, 3)
                    if (s, l, ci, "weights") in mutations:
                        wt = mutate(wt, 5)
                    f.write(struct.pack("<4i", l, continue_pos, t, 0) + ids + wt)


def last_record_size():
    return 16 + CHUNK_T[-1] * K * 2 * 2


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
        build_stage(os.path.join(d, "feat.bin.%d" % lb), layers, 2, set(), None)

    # (b) diverging pair(s): ids at (chunk1, L17) for s4; weights-only at (chunk2, L33) for s2
    d = case("case_diverge")
    mut = {(3, 17, 0, "ids"), (1, 33, 1, "weights")}
    for lb, layers in STAGES:
        build_stage(os.path.join(d, "feat.bin.%d" % lb), layers, 4, mut, None)
    a, b, c = sha_str("reply-A"), sha_str("reply-B"), sha_str("reply-C")
    write_records(os.path.join(d, "records"), [[a, b], [a, c]])  # send order s1,s2,s3,s4

    # (c) torn middle chain: gap at layer 12 send 1, mid-file
    d = case("case_torn")
    for lb, layers in STAGES:
        build_stage(os.path.join(d, "feat.bin.%d" % lb), layers, 2, set(),
                    None if lb != 0 else (0, 12))

    # (d) truncated tail: .0 final record missing, .30 final record partial
    d = case("case_trunc_tail")
    for lb, layers in STAGES:
        p = os.path.join(d, "feat.bin.%d" % lb)
        build_stage(p, layers, 2, set(), None)
        size = os.path.getsize(p)
        cut = last_record_size() if lb == 0 else last_record_size() - 100  # .0: whole record gone; .30: partial
        with open(p, "r+b") as f:
            f.truncate(size - cut)

    for root, _dirs, files in os.walk(OUT):
        for name in sorted(files):
            p = os.path.join(root, name)
            print("%9d  %s" % (os.path.getsize(p), os.path.relpath(p, OUT)))


if __name__ == "__main__":
    main()
