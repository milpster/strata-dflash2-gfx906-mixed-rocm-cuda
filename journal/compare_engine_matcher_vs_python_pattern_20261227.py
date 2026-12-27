import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "terminal" / "tools"))
import regex
import strata_tokenizer as ST

HEADER = ROOT / "engine" / "src" / "nemochonk" / "nc_tekken_unicode.hpp"
CPP = ROOT / "engine" / "src" / "nemochonk" / "nc_tekken.hpp"


def parse_table(name):
    text = HEADER.read_text()
    m = re.search(r"static constexpr CpRange " + name + r"\[\] = \{(.*?)\n\};", text, re.S)
    return [(int(a, 16), int(b, 16)) for a, b in re.findall(r"\{(0x[0-9A-Fa-f]+)u,(0x[0-9A-Fa-f]+)u\}", m.group(1))]


TAB = {n: parse_table(n) for n in ("kCatL", "kCatN", "kCatUpperMix", "kCatLowerMix")}


def in_ranges(cp, arr):
    lo, hi = 0, len(arr)
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if cp < arr[mid][0]:
            hi = mid
        elif cp > arr[mid][1]:
            lo = mid + 1
        else:
            return True
    return False


is_L = lambda cp: in_ranges(cp, TAB["kCatL"])
is_N = lambda cp: in_ranges(cp, TAB["kCatN"])
is_upper_mix = lambda cp: in_ranges(cp, TAB["kCatUpperMix"])
is_lower_mix = lambda cp: in_ranges(cp, TAB["kCatLowerMix"])


def is_ws(cp):
    if cp <= 0x20:
        return cp == 0x20 or 0x09 <= cp <= 0x0D
    if cp < 0x1680:
        return cp == 0x85 or cp == 0xA0
    if cp <= 0x200A:
        return cp == 0x1680 or cp >= 0x2000
    return cp in (0x2028, 0x2029, 0x202F, 0x205F, 0x3000)


def match_piece(cps, i):
    n = len(cps)
    if i >= n:
        return i + 1

    def alt1_prefix(cp):
        return cp != 13 and cp != 10 and not is_L(cp) and not is_N(cp)

    for with_pref in (1, 0):
        if with_pref and not alt1_prefix(cps[i]):
            continue
        p0 = i + 1 if with_pref else i
        u = p0
        while u < n and is_upper_mix(cps[u]):
            u += 1
        l = u
        while l < n and is_lower_mix(cps[l]):
            l += 1
        if l == u and u > p0 and is_lower_mix(cps[u - 1]):
            l = u
            u -= 1
        if l > u:
            return l

    for with_pref in (1, 0):
        if with_pref and not alt1_prefix(cps[i]):
            continue
        p0 = i + 1 if with_pref else i
        u = p0
        while u < n and is_upper_mix(cps[u]):
            u += 1
        if u > p0:
            l = u
            while l < n and is_lower_mix(cps[l]):
                l += 1
            return l

    if is_N(cps[i]):
        j = i
        while j < n and is_N(cps[j]):
            j += 1
        rem = (j - i) % 3
        return i + (3 if rem == 0 else rem)

    p0 = i + 1 if cps[i] == 0x20 else i
    j = p0
    while j < n and not is_ws(cps[j]) and not is_L(cps[j]) and not is_N(cps[j]):
        j += 1
    if j > p0:
        while j < n and cps[j] in (13, 10, 0x2F):
            j += 1
        return j

    j = i
    while j < n and is_ws(cps[j]):
        j += 1
    k = j
    while k > i and cps[k - 1] not in (13, 10):
        k -= 1
    if k > i:
        return k

    j = i
    while j < n and is_ws(cps[j]):
        j += 1
    if j > i:
        if j == n:
            return j
        if j - i >= 2:
            return j - 1

    j = i
    while j < n and is_ws(cps[j]):
        j += 1
    if j > i:
        return j
    return i + 1


def cpp_pieces(text):
    cps = [ord(c) for c in text]
    out = []
    i = 0
    n = len(cps)
    while i < n:
        nxt = match_piece(cps, i)
        if nxt <= i:
            nxt = i + 1
        out.append(text[i:nxt])
        i = nxt
    return out


PY = regex.compile(ST.NEMOCHONK_PATTERN)


def py_pieces(text):
    return PY.findall(text)


CASES = [
    "1234567", "12", "a 12345", "1234567890", "don't", ' "x', "a: b", "  ", " ", "\t\t\t",
    "a\r\nb\rc\n", "\r\n\r\n", "path/to/file.py:12: error: foo", "a/b//c///d",
    "Hello, world! I'm fine.", "CamelCaseWord snake_case", "café naïve über ßtraße",
    "e\u0301 a\u0308 combining marks \u0301\u0308", "\u00a0nbsp\u3000ideo\u2003em",
    "emoji \U0001f600\U0001f680", "\u4f60\u597d\uff0c\u4e16\u754c", "\ud55c\uad6d\uc5b4",
    "1,234,567.89", "0xdeadbeef 007", "x\n\n\ny", " * item\n * item2\n",
    "[INST] literal [/INST] [TOOL_CALLS]", "SELECT * FROM t WHERE id IN (1,2,3)",
    "\"a\": \"b\", \"c\": 12345678901234567890", "\u040f\u0457\u0457 123\u0660\u0661\u0662",
    "\u2070\u00b2\u00b3 numbers", "word   trailing   ", "\n\n   \n", "12\U0001d7ce3", "١٢٣٤٥",
]


def load_corpus_texts():
    out = []
    corpus = ROOT / "bench" / "ab-v0210" / "rpcprof" / "out" / "port-ab-20261123" / "corpus"
    for p in sorted(corpus.glob("*.bin")):
        out.append((str(p.relative_to(ROOT)), p.read_text(encoding="utf-8", errors="replace")))
    wiki = Path("/archive/Downloads/wiki.test.raw")
    if wiki.is_file():
        out.append((str(wiki), wiki.read_text(encoding="utf-8", errors="replace")[:400000]))
    tok_src = ROOT / "terminal" / "serve" / "test_nemochonk_tokenizer.py"
    m = re.search(r"CORPUS = \[(.*?)\n\]", tok_src.read_text(), re.S)
    if m:
        out.append(("test_corpus_literals", m.group(1)))
    return out


def report(name, text):
    a = cpp_pieces(text)
    b = py_pieces(text)
    if a == b:
        print(f"MATCH   {name}: {len(a)} pieces, {len(text)} chars")
        return True
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    print(f"DIFFER  {name}: cpp {len(a)} vs py {len(b)} pieces; first diff at {first}: "
          f"cpp={a[first:first+3]!r} py={b[first:first+3]!r}")
    return False


def main():
    ok = True
    for case in CASES:
        ok &= report(repr(case)[:46], case)
    for name, text in load_corpus_texts():
        ok &= report(name, text)
    print("ALL MATCH" if ok else "MISMATCHES FOUND")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
