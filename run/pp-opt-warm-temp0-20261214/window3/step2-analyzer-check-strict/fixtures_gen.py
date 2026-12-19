import json, re, shutil, struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FX = ROOT / "fixtures"

def h(i):
    return "%04x" % (0x1000 + i)

def s0(zero_tail=True):
    return [h(i) for i in range(23)] + (["8383"] * 11 if zero_tail else [h(100 + i) for i in range(11)])

def s1():
    return [h(200 + i) for i in range(14)]

def gdn_text(lines):
    return ["strata serve: start",
            "strata prefill: timing noise line"] + [
            "strata prefill: GDN_HASH " + " ".join(x) for x in lines]

def claims(tag, layer1_bad=False):
    out = []
    for L in (0, 1, 2):
        cand = ["3/c12/r1/h0/s1/x0", "7/c9/r0/h1/s0/x1"]
        if L == 1 and layer1_bad:
            cand = ["3/c11/r1/h0/s1/x0", "7/c9/r0/h1/s0/x1", "9/c2/r0/h0/s0/x0"]
        out.append("strata claim-trace: layer=%d tok=16384 pairs=131072 rows=512 sel=%d cand=[%s]"
                   % (L, 64 if not (L == 1 and layer1_bad) else 65, ",".join(cand)))
    return out

def serve_done(n):
    return ["strata serve: prompt %d tokens = 0 reused + %d read in 1 ms (1.0 tok/s),"
            " 1 generated in 1 ms (1.0 tok/s), drafts accepted 0 of 0, 0 cached" % (n, n)]

def write_leg(d, name, gdn_lines, claims_lines=None, done=True):
    lines = gdn_text(gdn_lines)
    if claims_lines:
        lines += claims_lines
    if done:
        lines += serve_done(16)
    (d / "records" / ("leg_%s.engine-log.txt" % name)).write_text("\n".join(lines) + "\n")

def base_legs():
    return [s0(), s1(), s0(), s1(), s0(), s1(), s0(), s1()]

def write_bin(d, recs):
    with (d / "records" / "second-token-logits.bin").open("wb") as f:
        for vocab, pick, logits in recs:
            f.write(struct.pack("<6q", vocab, 154734, 154734, 0, 1, pick))
            f.write(struct.pack("<%df" % vocab, *logits))

def write_first(d, row):
    for i in range(3):
        (d / ("records/first-logits.%d" % i)).write_bytes(struct.pack("<%df" % len(row), *row))

def mk(name):
    d = FX / name
    if d.exists():
        shutil.rmtree(d)
    (d / "records").mkdir(parents=True)
    return d

def std_legs(d, mutate=None, claims_kwargs=None):
    for n in ("warmup", "warm_repeat_1", "warm_repeat_2"):
        gl = base_legs()
        cl = claims(n, **({} if claims_kwargs is None else claims_kwargs(n)))
        done = True
        if mutate:
            gl, cl, done = mutate(n, gl, cl, done)
        write_leg(d, n, gl, cl, done)

R_OK = [1.0, 0.5, 0.25, 0.125]
A_ROW = [1.00, 0.97, 0.0, 0.0]
B_ROW = [0.97, 1.00, 0.0, 0.0]

def fx_identical():
    d = mk("fx_identical")
    std_legs(d, claims_kwargs=lambda n: {})
    write_bin(d, [(4, 1, R_OK)] * 3)
    write_first(d, R_OK)

def fx_ambiguous():
    d = mk("fx_ambiguous")
    std_legs(d, claims_kwargs=lambda n: {})
    write_bin(d, [(4, 0, A_ROW), (4, 0, A_ROW), (4, 1, B_ROW)])
    write_first(d, R_OK)

def fx_collision_g():
    d = mk("fx_collision_g")
    def mut(n, gl, cl, done):
        if n == "warm_repeat_2":
            gl[2][5] = "abcd"
        return gl, cl, done
    std_legs(d, mutate=mut, claims_kwargs=lambda n: {})
    write_bin(d, [(4, 1, R_OK)] * 3)
    write_first(d, R_OK)

def fx_zero_collision():
    d = mk("fx_zero_collision")
    def mut(n, gl, cl, done):
        if n == "warm_repeat_2":
            gl[0][30] = "abcd"
        return gl, cl, done
    std_legs(d, mutate=mut, claims_kwargs=lambda n: {})
    write_bin(d, [(4, 1, R_OK)] * 3)
    write_first(d, R_OK)

def fx_first_differ():
    d = mk("fx_first_differ")
    std_legs(d, claims_kwargs=lambda n: {})
    write_bin(d, [(4, 1, R_OK)] * 3)
    write_first(d, R_OK)
    (d / "records/first-logits.2").write_bytes(struct.pack("<%df" % len(R_OK), 1.0, 0.5, 0.25, 0.0))

def fx_claimdiff():
    d = mk("fx_claimdiff")
    std_legs(d, claims_kwargs=lambda n: dict(layer1_bad=(n == "warm_repeat_2")))
    write_bin(d, [(4, 1, R_OK)] * 3)
    write_first(d, R_OK)

def fx_missing():
    d = mk("fx_missing")
    std_legs(d, claims_kwargs=lambda n: {})
    write_bin(d, [(4, 1, R_OK)] * 3)
    write_first(d, R_OK)
    (d / "records/leg_warmup.engine-log.txt").unlink()

def fx_badbin():
    d = mk("fx_badbin")
    std_legs(d, claims_kwargs=lambda n: {})
    write_bin(d, [(4, 1, R_OK)] * 3)
    b = d / "records/second-token-logits.bin"
    b.write_bytes(b.read_bytes()[:-10])
    write_first(d, R_OK)

def fx_record2():
    d = mk("fx_record2")
    std_legs(d, claims_kwargs=lambda n: {})
    write_bin(d, [(4, 1, R_OK)] * 2)
    write_first(d, R_OK)

def fx_misaligned():
    d = mk("fx_misaligned")
    def mut(n, gl, cl, done):
        if n == "warmup":
            gl = gl + [s1()]
        return gl, cl, done
    std_legs(d, mutate=mut, claims_kwargs=lambda n: {})
    write_bin(d, [(4, 1, R_OK)] * 3)
    write_first(d, R_OK)

def fx_cut():
    d = mk("fx_cut")
    def mut(n, gl, cl, done):
        if n == "warm_repeat_2":
            done = False
        return gl, cl, done
    std_legs(d, mutate=mut, claims_kwargs=lambda n: {})
    write_bin(d, [(4, 1, R_OK)] * 3)
    write_first(d, R_OK)

EXPECT = {
    "fx_identical": ("identical", 0),
    "fx_ambiguous": ("ambiguous", 0),
    "fx_collision_g": ("ambiguous", 0),
    "fx_claimdiff": ("identical", 0),
    "fx_zero_collision": ("ambiguous", 0),
    "fx_first_differ": ("mismatch", 0),
    "fx_missing": ("invalid", 3),
    "fx_badbin": ("invalid", 2),
    "fx_record2": ("invalid", 2),
    "fx_misaligned": ("invalid", 2),
    "fx_cut": ("invalid", 2),
}

for f in (fx_identical, fx_ambiguous, fx_collision_g, fx_zero_collision, fx_first_differ, fx_claimdiff, fx_missing,
          fx_badbin, fx_record2, fx_misaligned, fx_cut):
    f()
print("fixtures:", sorted(p.name for p in FX.iterdir()))
print(json.dumps(EXPECT, indent=1))
