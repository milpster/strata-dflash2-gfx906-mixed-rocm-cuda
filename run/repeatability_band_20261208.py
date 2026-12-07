import json, glob, os, re
# repeatability_band_20261208.py - per-leg speed extract from the
# repeatability-20261208 records (pp80k corpus, cold passes): gen tok/s,
# PP tok/s, ms/window, acceptance; then the SINGLE-BOOT drift band (champ
# p1-p6, one boot) and the binary interleave (champ p7-p9 vs prev p7-p9)
# scored against that band.
BASE = "/mnt/srcds/Strata/bench/fault-va/out/repeatability-20261208/records"
rows = {}
for f in sorted(glob.glob(BASE + "/cmp-*-pp80k.json")):
    d = json.load(open(f))
    name = os.path.basename(f).replace(".json", "")
    with open(d["elog"], "rb") as fh:
        fh.seek(d["elog_start"]); raw = fh.read(d["elog_end"] - d["elog_start"])
    txt = raw.replace(bytes([0]), b"").decode("utf-8", "replace")
    g = re.search(r"(\d+) generated in (\d+) ms", txt)
    r = re.search(r"read in (\d+) ms \(([\d.]+) tok/s\)", txt)
    w = re.search(r"([\d.]+) ms/window", txt)
    a = re.search(r"drafts accepted (\d+) of (\d+)", txt)
    tps = int(g.group(1)) * 1000.0 / int(g.group(2)) if g else 0.0
    rows[name] = dict(
        wall=d.get("wall_s", 0.0), gen_tps=tps,
        rd_tps=float(r.group(2)) if r else 0.0,
        ms_win=float(w.group(1)) if w else 0.0,
        acc="%s/%s" % (a.group(1), a.group(2)) if a else "?",
        sha=str(d.get("sha256"))[:12], swap=d.get("mem", {}).get("max_swap_used_mib"))
    print("%-28s wall %7.1f s  gen %5.1f tok/s  PP %6.1f tok/s  ms/win %6.2f  acc %8s  sha %s  swap %s" % (
        name, rows[name]["wall"], rows[name]["gen_tps"], rows[name]["rd_tps"],
        rows[name]["ms_win"], rows[name]["acc"], rows[name]["sha"], rows[name]["swap"]))

def stats(tag, keys):
    v = [rows[k] for k in keys if k in rows]
    for f in ("gen_tps", "ms_win", "wall"):
        x = [r[f] for r in v if r[f]]
        if not x:
            continue
        m = sum(x) / len(x)
        print("%s %s: n=%d  min %.2f  max %.2f  mean %.2f  SPREAD %.1f%%" % (
            tag, f, len(x), min(x), max(x), m, (max(x) - min(x)) / m * 100))

k1 = ["cmp-champ-p%d-pp80k" % i for i in range(1, 7)]
k2c = ["cmp-champ-p%d-pp80k" % i for i in range(7, 10)]
k2p = ["cmp-prev-p%d-pp80k" % i for i in range(7, 10)]
print("\n== PHASE 1 single-boot drift band (champ, cold, one boot) ==")
stats("champ-boot", k1)
print("\n== PHASE 2 binary interleave (cold cycles) ==")
stats("champ-x ", k2c)
stats("prev-x  ", k2p)
d = [(rows[a]["gen_tps"], rows[b]["gen_tps"]) for a, b in zip(k2c, k2p) if a in rows and b in rows]
if d:
    print("binary delta (champ vs prev, per round):", ", ".join(
        "%+.1f%%" % ((c - p) / p * 100) for c, p in d))
    print("DECISION RULE: if |binary delta| < phase-1 SPREAD, the binaries are indistinguishable (at par).")