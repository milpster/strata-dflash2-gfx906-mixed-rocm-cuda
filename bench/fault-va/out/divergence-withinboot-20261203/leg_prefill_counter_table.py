#!/usr/bin/env python3
# leg_prefill_counter_table.py
# Independent re-derivation of the prefill-counter divergence table for the
# castagna A/B window (2026-12-03). READ-ONLY over the records dir.
#
# 14 A-arms legs: cold request (requests[0]) -> engine-log byte window (NULs
# stripped) -> per-(gpu,chunk) MMQ counter tuple:
#   "strata prefill timing: chunk N gpu=G MMQ groups gate/up X down Y
#    | sum(maxr) gate/up A down B | sum(ngx) gate/up C down D | ..."
# diff vs A0-r1 req0. First-diff ordered chunk-major (gpu0 before gpu1); the
# gpu-major alternative (all gpu0 keys first) is also printed for legs where it
# would change the first-diff cell.
#
# TESTPREFAULT (same-boot repeats): that boot logged the OLD timing format with
# NO gpu tag and TWO lines per chunk (gpu0 line first, then gpu1); ZERO MMQ
# lines in the whole log -> MMQ comparison impossible. Cold sends are compared
# chunk-wise on (chunk, occurrence=slot0/1): tokens, experts_host, PLE, setup,
# sync, after. wall(ms) excluded (boot-variable). Warm sends (no prefill chunk
# lines) -> NOT COMPARABLE.

import json, os, re, glob

ROOT = "/mnt/srcds/Strata"
RECDIR = f"{ROOT}/bench/fault-va/out/castagna-ab-window-2026-12-03/records"
LEGS = ["A0-r1","A0-r2","A1-r1","A1-r2","A2-r1","A2-r2","A3-r1","A3-r2",
        "A4-r1","A4-r2","A5-r1","A5-r2","A6-r1","A6-r2"]

RE_MMQ = re.compile(
    r"strata prefill timing: chunk (\d+) gpu=(\d+) MMQ groups gate/up (\d+) down (\d+)"
    r" \| sum\(maxr\) gate/up (\d+) down (\d+) \| sum\(ngx\) gate/up (\d+) down (\d+)")
RE_OLD = re.compile(
    r"strata prefill timing: chunk (\d+) tokens (\d+) wall (\d+) ms \| "
    r"experts_host (\d+), PLE (\d+), host setup (\d+), host sync (\d+), host after (\d+)")

def read_window(elog, start, end):
    path = elog if os.path.isabs(elog) else os.path.join(ROOT, elog)
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read(end - start)
    return data.replace(b"\0", b"")

def build(elog, start, end, rx, vgroups):
    """MMQ -> key (gpu, chunk). OLD -> key (chunk, occurrence) [gpu slot by order]."""
    m, conflicts, seen = {}, [], {}
    for ln in read_window(elog, start, end).split(b"\n"):
        mt = rx.search(ln.decode("utf-8", errors="replace"))
        if not mt:
            continue
        if rx is RE_MMQ:
            key = (int(mt.group(2)), int(mt.group(1)))
        else:
            c = int(mt.group(1))
            key = (c, seen.get(c, 0))
            seen[c] = seen.get(c, 0) + 1
        tup = tuple(int(mt.group(i)) for i in vgroups)
        if key in m and m[key] != tup:
            conflicts.append(f"CONFLICT {key}")
        m[key] = tup
    return m, conflicts

M_FIELDS = ["gu_groups","dn_groups","gu_maxr","dn_maxr","gu_ngx","dn_ngx"]
O_FIELDS = ["tokens","experts_host","PLE","setup","sync","after"]  # wall excluded

def diffs(ref, other, fields, order):
    dk, per = [], []
    for k in sorted(set(ref) | set(other), key=order):
        a, b = ref.get(k), other.get(k)
        if a is None or b is None:
            dk.append(k); per.append((k, None, None, [f"missing_{'ref' if a is None else 'cmp'}"])); continue
        if a != b:
            fd = [fields[i] for i in range(len(fields)) if a[i] != b[i]]
            dk.append(k); per.append((k, a, b, fd))
    return dk, per

def main():
    legs = {}
    for leg in LEGS:
        js = sorted(glob.glob(f"{RECDIR}/{leg}/*.json")); assert len(js) == 1
        j = json.load(open(js[0])); r0 = j["requests"][0]
        m, cf = build(j["elog"], r0["elog_start"], r0["elog_end"], RE_MMQ, range(3, 9))
        legs[leg] = dict(js=js[0], log=j["elog"], s=r0["elog_start"], e=r0["elog_end"],
                         sha=r0["response_sha256"], map=m, cf=cf,
                         pid=j.get("mem",{}).get("engine_pid"))
    ref = legs["A0-r1"]
    print("REFERENCE A0-r1 req0:", os.path.basename(ref["log"]),
          f"window=[{ref['s']}:{ref['e']}]", f"keys={len(ref['map'])}",
          "chunks=", sorted({c for _, c in ref["map"]}))
    print()
    o_c = lambda k: (k[1], k[0])   # chunk-major (gpu0 first)
    o_g = lambda k: k              # gpu-major
    print("=== 14-LEG TABLE (chunk-major first) ===")
    print(f"{'leg':8} {'1st(chmaj)':14} {'1st(gpu-major)':14} {'n_keys':6} fields")
    allper = {}
    for leg in LEGS:
        L = legs[leg]
        dk, per = diffs(ref["map"], L["map"], M_FIELDS, o_c)
        allper[leg] = per
        dkg, _ = diffs(ref["map"], L["map"], M_FIELDS, o_g)
        f1 = f"gpu{dk[0][0]} c{dk[0][1]}" if dk else "none"
        f2 = f"gpu{dkg[0][0]} c{dkg[0][1]}" if dkg else "none"
        fs = sorted({f for _, _, _, fd in per for f in fd})
        print(f"{leg:8} {f1:14} {f2:14} {len(dk):6} {','.join(fs) if fs else '-'}")
    print()
    print("--- per-key diff details (ref -> leg; fields = which of groups/ngx/maxr differ) ---")
    for leg in LEGS:
        per = allper[leg]
        if not per:
            print(f"{leg}: IDENTICAL"); continue
        for k, a, b, fd in per:
            if a is None or b is None:
                print(f"{leg}: gpu{k[0]} chunk{k[1]} {fd[0]}")
            else:
                d = "; ".join(f"{f}:{x}->{y}" for f, x, y in zip(M_FIELDS, a, b) if x != y)
                print(f"{leg}: gpu{k[0]} chunk{k[1]} [{d}]")
    print()
    print("--- attribution (14 legs) ---")
    for leg in LEGS:
        L = legs[leg]
        print(f"{leg:8} json={L['js'].split('/records/')[-1]} log={os.path.basename(L['log'])} "
              f"req=0 window=[{L['s']}:{L['e']}] keys={len(L['map'])} resp_sha={L['sha'][:12]} "
              f"pid={L['pid']}" + ((" CONFLICTS:" + ",".join(L['cf'])) if L['cf'] else ""))

    print()
    print("=== TESTPREFAULT same-boot sends ===")
    sends = {}
    for js in sorted(glob.glob(f"{RECDIR}/TESTPREFAULT/*.json")):
        j = json.load(open(js)); name = os.path.basename(js)[:-5]
        for r in j["requests"]:
            m, cf = build(j["elog"], r["elog_start"], r["elog_end"], RE_OLD, [2,4,5,6,7,8])
            sends[(name, r["index"])] = dict(log=j["elog"], s=r["elog_start"], e=r["elog_end"],
                                             wall=r["wall_s"], sha=r["response_sha256"], map=m, cf=cf)
    for p in sorted({os.path.join(ROOT, V['log']) for V in sends.values()}):
        whole = open(p, "rb").read().replace(b"\0", b"")
        print(f"log {os.path.basename(p)}: MMQ lines WHOLE-LOG = {whole.count(b'MMQ groups')}, "
              f"old-format lines = {whole.count(b'prefill timing: chunk')}")
    colds = [k for k, V in sorted(sends.items(), key=lambda kv: kv[1]["s"]) if V["map"]]
    cref = colds[0]
    print(f"cold reference: {cref} (earliest send with prefill chunk lines)")
    print(f"{'send':32} {'status':8} {'1st-diff':10} {'n_keys':6} fields")
    for k, V in sorted(sends.items(), key=lambda kv: kv[1]["s"]):
        tag = f"{k[0]} req{k[1]}"
        if not V["map"]:
            print(f"{tag:32} {'WARM':8} NOT COMPARABLE (0 prefill chunk lines, wall={V['wall']:.1f}s)")
            continue
        if k == cref:
            print(f"{tag:32} {'COLD-ref':8} n/a        {len(V['map']):6} -"); continue
        dk, per = diffs(sends[cref]["map"], V["map"], O_FIELDS, lambda kk: kk)
        first = f"slot{dk[0][0]}c{dk[0][1]}" if dk else "none"
        fs = sorted({f for _, _, _, fd in per for f in fd})
        print(f"{tag:32} {'COLD':8} {first:10} {len(dk):6} {','.join(fs) if fs else '-'}")
        for kk, a, b, fd in per:
            if a and b:
                d = "; ".join(f"{f}:{x}->{y}" for f, x, y in zip(O_FIELDS, a, b) if x != y)
                print(f"    chunk{kk[0]} slot{kk[1]} [{d}]")
    print()
    print("--- TESTPREFAULT attribution ---")
    for k, V in sorted(sends.items(), key=lambda kv: kv[1]["s"]):
        print(f"{k[0]} req{k[1]}: log={os.path.basename(V['log'])} window=[{V['s']}:{V['e']}] "
              f"chunk_lines={len(V['map'])} wall={V['wall']:.1f}s resp_sha={V['sha'][:12]}"
              + ((" CONFLICTS:" + ",".join(V['cf'])) if V['cf'] else ""))

if __name__ == "__main__":
    main()
