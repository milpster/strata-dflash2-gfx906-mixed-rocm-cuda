"""The engine's Unicode tables vs the regex classes the Python pattern uses, and what it costs.

nc_tekken_unicode.hpp replaces \\p{L}/\\p{N}/[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]/... with sorted
codepoint ranges.  This parses them, compares against regex 2025.11.3 over every codepoint, and
then counts how many codepoints of that drift set occur in the corpora this box tokenizes.
"""
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "terminal" / "tools"))
import regex

HEADER = ROOT / "engine" / "src" / "nemochonk" / "nc_tekken_unicode.hpp"
TABLES = {
    "kCatL": r"\p{L}",
    "kCatN": r"\p{N}",
    "kCatUpperMix": r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]",
    "kCatLowerMix": r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]",
}
CORPORA = [Path("/mnt/srcds/land-nemochonk/merge/bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus"),
           Path("/archive/Downloads/wiki.test.raw"),
           Path("/mnt/srcds/land-nemochonk/merge/data/quant_quality/wikitext2/wiki.test.raw")]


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


def cpp_is_ws(cp):
    if cp <= 0x20:
        return cp == 0x20 or 0x09 <= cp <= 0x0D
    if cp < 0x1680:
        return cp == 0x85 or cp == 0xA0
    if cp <= 0x200A:
        return cp == 0x1680 or cp >= 0x2000
    return cp in (0x2028, 0x2029, 0x202F, 0x205F, 0x3000)


def runs_of(mismatch):
    runs, cur = [], None
    for cp, side in mismatch:
        if cur and cur[2] == side and cp == cur[1] + 1:
            cur = (cur[0], cp, side)
            continue
        if cur:
            runs.append(cur)
        cur = (cp, cp, side)
    if cur:
        runs.append(cur)
    return runs


def drift_codepoints():
    out = set()
    for name, pattern in TABLES.items():
        arr, rx = parse(name), regex.compile(pattern)
        for cp in range(0x110000):
            if 0xD800 <= cp <= 0xDFFF:
                continue
            if covers(arr, cp) != (rx.fullmatch(chr(cp)) is not None):
                out.add(cp)
    return out


def main():
    print(f"regex {regex.__version__}, unicodedata {unicodedata.unidata_version}")
    all_drift = set()
    for name, pattern in TABLES.items():
        arr = parse(name)
        rx = regex.compile(pattern)
        mismatch = []
        for cp in range(0x110000):
            if 0xD800 <= cp <= 0xDFFF:
                continue
            a = covers(arr, cp)
            b = rx.fullmatch(chr(cp)) is not None
            if a != b:
                mismatch.append((cp, "py_only" if b else "cpp_only"))
                all_drift.add(cp)
        runs = runs_of(mismatch)
        print(f"\n{name} ({pattern}): {len(arr)} ranges, {len(mismatch)} codepoints differ "
              f"in {len(runs)} runs")
        for lo, hi, side in runs:
            try:
                label = unicodedata.name(chr(lo))[:38]
            except ValueError:
                label = "<unnamed>"
            print(f"  {side:8s} U+{lo:04X}-U+{hi:04X} n={hi - lo + 1:5d} {label}")
    ws = regex.compile(r"\s")
    ws_bad = [cp for cp in range(0x0, 0x10000) if cpp_is_ws(cp) != (ws.fullmatch(chr(cp)) is not None)]
    print(f"\nis_ws vs \\s over U+0000-U+FFFF: {len(ws_bad)} mismatches {[hex(c) for c in ws_bad[:10]]}")

    print(f"\ndrift codepoints (union of the four classes): {len(all_drift)}")
    files = []
    for entry in CORPORA:
        files += sorted(entry.glob("*.bin")) if entry.is_dir() else ([entry] if entry.is_file() else [])
    print("occurrences of any drift codepoint in the corpora this box tokenizes:")
    for path in files:
        text = path.read_text(encoding="utf-8")
        hits = {}
        for ch in text:
            if ord(ch) in all_drift:
                hits[ord(ch)] = hits.get(ord(ch), 0) + 1
        non_ascii = sum(1 for ch in text if ord(ch) > 127)
        print(f"  {path.name:34s} chars {len(text):8d} non-ASCII {non_ascii:6d} drift {len(hits)} "
              f"{[hex(c) for c in list(hits)[:4]]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())