#!/usr/bin/env python3
"""Read-only token-id extraction and divergence finder for Strata .sess captures (format v2).

Validates the v2 header (magic, version, header_size, header_hash) and refuses on
mismatch. Parses the manifest sections to the TOKENS section, reads the int32
little-endian live token array, and reports per-pair divergence within the
generated span.

Never writes to, moves, or deletes any .sess file.
"""
import argparse
import hashlib
import struct
import sys
from pathlib import Path

# ---- format constants (src/core/conversation_file.cpp, format v2) ----
MAGIC = b"STRSESS\x02"
VERSION = 2
K_HEADER = 64
K_TRAILER = 32
SEC_TOKENS = 0x4E4B4F54  # "TOKN"
SEC_REGIONS = 0x4B534452  # "RSDK"
SEC_END = 0

# session_hash64 (SessionHasher), constants at conversation_file.cpp:79-83
P1 = 0x9E3779B185EBCA87
P2 = 0xC2B2AE3D27D4EB4F
P3 = 0x165667B19E3779F9
P4 = 0x85EBCA77C2B2AE63
P5 = 0x27D4EB2F165667C5
MASK = (1 << 64) - 1


def rotl(x, r):
    return ((x << r) | (x >> (64 - r))) & MASK


def round1(acc, w):
    return (rotl((acc + w * P2) & MASK, 31) * P1) & MASK


def load64(p):
    return int.from_bytes(p[:8], "little")


class SessionHasher:
    def __init__(self, seed):
        self.lane = [(seed + P1 + P2) & MASK, (seed + P2) & MASK, seed & MASK, (seed - P1) & MASK]
        self.pending = b""
        self.total = 0

    def block(self, p):
        for i in range(4):
            self.lane[i] = round1(self.lane[i], load64(p[i * 8:]))

    def update(self, data):
        self.total += len(data)
        if self.pending:
            take = min(len(data), 32 - len(self.pending))
            self.pending += data[:take]
            data = data[take:]
            if len(self.pending) < 32:
                return
            self.block(self.pending)
            self.pending = b""
        off = 0
        while len(data) - off >= 32:
            self.block(data[off:off + 32])
            off += 32
        if len(data) > off:
            self.pending = data[off:]

    def digest(self):
        h = (rotl(self.lane[0], 1) + rotl(self.lane[1], 7) + rotl(self.lane[2], 12) + rotl(self.lane[3], 18)) & MASK
        for lane in self.lane:
            h ^= round1(0, lane)
            h = (h * P1 + P4) & MASK
        h = (h + self.total) & MASK
        pending = self.pending
        i = 0
        while i + 8 <= len(pending):
            h ^= round1(0, load64(pending[i:]))
            h = (rotl(h, 27) * P1 + P4) & MASK
            i += 8
        while i < len(pending):
            h ^= (pending[i] * P5) & MASK
            h = (rotl(h, 11) * P1) & MASK
            i += 1
        h ^= h >> 33
        h = (h * P2) & MASK
        h ^= h >> 29
        h = (h * P3) & MASK
        h ^= h >> 32
        return h


def session_hash64(data, seed=0):
    hasher = SessionHasher(seed)
    hasher.update(data)
    return hasher.digest()


def filename_count(path):
    name = Path(path).name
    # e.g. A0-conv-1-76278t-18453298.sess
    parts = name.split("-")
    for part in parts:
        if part.endswith("t") and part[:-1].isdigit():
            return int(part[:-1])
    return None


def read_header(f, size):
    f.seek(0)
    h = f.read(K_HEADER)
    if len(h) != K_HEADER:
        raise ValueError("short read on header")
    if h[:8] != MAGIC:
        raise ValueError("bad magic %r (not a v2 Strata session file)" % h[:8])
    version, header_size = struct.unpack_from("<II", h, 8)
    model, config, payload, manifest_bytes, reserved, header_hash = struct.unpack_from("<QQQQQQ", h, 16)
    if version != VERSION:
        raise ValueError("unsupported version %d" % version)
    if header_size != K_HEADER:
        raise ValueError("bad header_size %d" % header_size)
    expected = session_hash64(h[:56], 0)
    if header_hash != expected:
        raise ValueError("header_hash mismatch: file=0x%016x computed=0x%016x" % (header_hash, expected))
    if reserved != 0:
        raise ValueError("reserved header field is not zero: %d" % reserved)
    if payload > size - K_HEADER - K_TRAILER:
        raise ValueError("payload %d exceeds size %d" % (payload, size))
    if manifest_bytes > payload or K_HEADER + manifest_bytes > size:
        raise ValueError("manifest_bytes %d out of bounds" % manifest_bytes)
    return dict(version=version, model=model, config=config, payload=payload,
                manifest_bytes=manifest_bytes, header_hash=header_hash)


def read_tokens(path):
    p = Path(path)
    size = p.stat().st_size
    with open(p, "rb") as f:
        header = read_header(f, size)
        f.seek(K_HEADER)
        manifest = f.read(header["manifest_bytes"])
        if len(manifest) != header["manifest_bytes"]:
            raise ValueError("short read on manifest")
    off = 0
    tokens = None
    cvec = None
    regions_count = None
    while True:
        if off + 12 > len(manifest):
            raise ValueError("manifest ended before kSecEnd")
        tag, body_len = struct.unpack_from("<IQ", manifest, off)
        off += 12
        if tag == SEC_END:
            break
        if body_len > len(manifest) - off:
            raise ValueError("section length %d exceeds manifest remainder %d" % (body_len, len(manifest) - off))
        if tag == SEC_TOKENS:
            body = manifest[off:off + body_len]
            if len(body) < 16:
                raise ValueError("TOKENS section too small")
            cvec = struct.unpack_from("<Q", body, 0)[0]
            count = struct.unpack_from("<Q", body, 8)[0]
            if 16 + count * 4 != body_len:
                raise ValueError("TOKENS length %d != 16 + %d*4" % (body_len, count))
            tokens = list(struct.unpack_from("<%di" % count, body, 16))
        if tag == SEC_REGIONS:
            if body_len < 8:
                raise ValueError("REGIONS section too small")
            regions_count = struct.unpack_from("<Q", manifest, off)[0]
        off += body_len
    if tokens is None:
        raise ValueError("no TOKENS section in manifest")
    if regions_count is None:
        raise ValueError("no REGIONS section in manifest")
    table_bytes = 8 + regions_count * 8
    expected_size = K_HEADER + header["payload"] + table_bytes + K_TRAILER
    if expected_size != size:
        raise ValueError("size %d != header+payload+table+trailer %d" % (size, expected_size))

    raw = struct.pack("<%di" % len(tokens), *tokens)
    digest = hashlib.sha256(raw).hexdigest()
    return dict(path=str(p), header=header, cvec=cvec, tokens=tokens, sha256=digest)


def parse_spec(spec):
    if ":" not in spec:
        raise argparse.ArgumentTypeError("spec must be PATH:COMPLETION_TOKENS")
    path, comp = spec.rsplit(":", 1)
    try:
        comp = int(comp)
    except ValueError:
        raise argparse.ArgumentTypeError("completion must be an integer: %r" % spec)
    if comp <= 0:
        raise argparse.ArgumentTypeError("completion must be positive: %r" % spec)
    return (path, comp)


def common_prefix_len(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def describe(cap):
    t = cap["tokens"]
    return {
        "path": Path(cap["path"]).name,
        "count": len(t),
        "filename_count": filename_count(cap["path"]),
        "first8": t[:8],
        "last8": t[-8:],
        "sha256": cap["sha256"],
    }


def main():
    ap = argparse.ArgumentParser(description="Read .sess v2 token ids and find divergence (read-only).")
    ap.add_argument("--pair", action="append", required=True,
                    help="a pair as two specs: --pair PATH:COMP PATH:COMP")
    ap.add_argument("--anchor-index", type=int, default=None,
                    help="expected index of the last prompt token (default: count - completion)")
    args = ap.parse_args()

    pairs = []
    for raw in args.pair:
        parts = raw.split()
        if len(parts) != 2:
            ap.error("--pair needs exactly two specs separated by whitespace: %r" % raw)
        pairs.append(tuple(parse_spec(p) for p in parts))

    cache = {}
    ordered = []
    for a, b in pairs:
        for path, comp in (a, b):
            key = (path, comp)
            if key not in cache:
                cache[key] = read_tokens(path)
                ordered.append(key)

    print("== captures ==")
    print("%-46s %8s %8s %4s %s" % ("capture", "count", "filet", "cvec", "sha256(int32 LE)"))
    for key in ordered:
        cap = cache[key]
        d = describe(cap)
        print("%-46s %8d %8s %4s %s" % (d["path"], d["count"], d["filename_count"], cap["cvec"], d["sha256"]))
        print("   first8 %s" % (d["first8"],))
        print("   last8  %s" % (d["last8"],))

    print("\n== sanity ==")
    ok = True
    for key in ordered:
        path, comp = key
        cap = cache[key]
        count = len(cap["tokens"])
        fc = filename_count(path)
        anchor = args.anchor_index if args.anchor_index is not None else count - comp
        problems = []
        if fc is not None and fc != count:
            problems.append("count %d != filename %dt" % (count, fc))
        if comp > count:
            problems.append("completion %d > count %d" % (comp, count))
        status = "OK" if not problems else "FAIL: " + "; ".join(problems)
        if problems:
            ok = False
        print("%-46s count=%d filet=%s comp=%d anchor_idx=%d -> %s"
              % (Path(path).name, count, fc, comp, anchor, status))

    # same-prompt family: ids at index 0 and at the anchor must agree across captures
    anchor_values = {}
    index0_values = {}
    for key in ordered:
        path, comp = key
        cap = cache[key]
        t = cap["tokens"]
        anchor = args.anchor_index if args.anchor_index is not None else len(t) - comp
        index0_values.setdefault(t[0], []).append(Path(path).name)
        if 0 <= anchor < len(t):
            anchor_values.setdefault(t[anchor], []).append(Path(path).name)
    print("index 0 id values: %s" % {k: v for k, v in index0_values.items()})
    print("anchor id values: %s" % {k: v for k, v in anchor_values.items()})
    if len(index0_values) != 1:
        print("FAIL: ids[0] differ across captures")
        ok = False
    if len(anchor_values) != 1:
        print("FAIL: anchor ids differ across captures")
        ok = False
    if not ok:
        print("\nSANITY FAILED: refusing to report divergence")
        return 2

    print("\n== pairs ==")
    for a_key, b_key in pairs:
        a = cache[a_key]["tokens"]
        b = cache[b_key]["tokens"]
        ca, cb = a_key[1], b_key[1]
        ga, gb = a[-ca:], b[-cb:]
        full_prefix = common_prefix_len(a, b)
        gen_prefix = common_prefix_len(ga, gb)
        same = (ga == gb)
        print("\nPAIR %s (comp %d) vs %s (comp %d)" % (Path(a_key[0]).name, ca, Path(b_key[0]).name, cb))
        print("  full-array lengths: %d vs %d; full-array common prefix: %d" % (len(a), len(b), full_prefix))
        print("  generated lengths: %d vs %d" % (len(ga), len(gb)))
        print("  generated identical: %s" % same)
        print("  generated common prefix length: %d" % gen_prefix)
        if not same and gen_prefix < min(len(ga), len(gb)):
            abs_a = len(a) - ca + gen_prefix
            print("  first differing generated index (span-relative): %d" % gen_prefix)
            print("  first differing absolute index: %d" % abs_a)
            print("  ids at that index: %d (A) vs %d (B)" % (ga[gen_prefix], gb[gen_prefix]))
        elif not same:
            print("  shorter generated span is a strict prefix of the longer; no differing index inside the overlap")
        else:
            print("  no differing generated index (identical generated spans)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
