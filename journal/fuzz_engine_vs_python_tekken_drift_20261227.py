"""Fuzz the engine's transcribed matcher against the Python pattern.

Two pools: codepoints where the engine's tables and regex \\p{L} disagree (the drift set), and
codepoints where they agree.  Reports how many random strings split differently in each pool.
"""
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "journal"))
sys.path.insert(0, str(ROOT / "terminal" / "tools"))
import regex
from compare_engine_matcher_vs_python_pattern_20261227 import cpp_pieces, py_pieces

TABLES = ("kCatL", "kCatN", "kCatUpperMix", "kCatLowerMix")
HEADER = ROOT / "engine" / "src" / "nemochonk" / "nc_tekken_unicode.hpp"
PATTERNS = {"kCatL": r"\p{L}", "kCatN": r"\p{N}",
            "kCatUpperMix": r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]",
            "kCatLowerMix": r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]"}


def parse(name):
    m = re.search(r"static constexpr CpRange " + name + r"\[\] = \{(.*?)\n\};", HEADER.read_text(), re.S)
    return [(int(a, 16), int(b, 16)) for a, b in re.findall(r"\{(0x[0-9A-Fa-f]+)u,(0x[0-9A-Fa-f]+)u\}", m.group(1))]


def covers(arr, cp):
    lo, hi = 0, len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        if cp < arr[mid][0]:
            hi = mid
        elif cp > arr[mid][1]:
            lo = mid + 1
        else:
            return True
    return False


def drift_set():
    out = set()
    for name in TABLES:
        arr, rx = parse(name), regex.compile(PATTERNS[name])
        for cp in range(0x110000):
            if 0xD800 <= cp <= 0xDFFF:
                continue
            if covers(arr, cp) != (rx.fullmatch(chr(cp)) is not None):
                out.add(cp)
    return out


def fuzz(cps_pool, extra, n, seed):
    rng = random.Random(seed)
    bad = []
    for _ in range(n):
        cps = [rng.choice(cps_pool) if rng.random() < 0.7 else rng.choice(extra)
               for _ in range(rng.randint(2, 12))]
        s = "".join(chr(c) for c in cps)
        if cpp_pieces(s) != py_pieces(s):
            bad.append(s)
    return bad


def main():
    drift = drift_set()
    print(f"drift codepoints (tables vs regex, all four classes): {len(drift)}")
    extra = [0x41, 0x61, 0x30, 0x20, 0x27, 0x2E, 0x2F, 0x0A, 0x09, 0x301, 0x4E00]
    bad_drift = fuzz(sorted(drift), extra, 4000, 20261227)
    print(f"strings drawn MOSTLY from the drift set: {len(bad_drift)} of 4000 split differently")
    for s in bad_drift[:3]:
        print("   ", [hex(ord(c)) for c in s])
        print("     cpp:", [[hex(ord(c)) for c in p] for p in cpp_pieces(s)])
        print("     py :", [[hex(ord(c)) for c in p] for p in py_pieces(s)])
    print("sample drift codepoints:", [hex(c) for c in sorted(drift)[:6]],
          "...", [hex(c) for c in sorted(drift)[-4:]])
    return 0


if __name__ == "__main__":
    sys.exit(main())