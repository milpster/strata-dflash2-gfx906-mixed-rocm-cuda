#!/usr/bin/env python3
# leg_prefill_counter_table_v2.py
# Re-derivation of the prefill-counter divergence table for the castagna A/B window
# (2026-12-03) under the FIXED counter keying. READ-ONLY over the records dir.
#
# v1 (leg_prefill_counter_table.py) keyed counters by the RAW absolute chunk number seen in
# the request-0 byte window: (gpu, chunk). That is wrong whenever the window also contains a
# wrap read, because the engine prints a request's prefill counters BEFORE that request's
# prompt line (measured: DIV-A1 send 5 = main prompt line, wrap counters, wrap prompt line).
# A6-r2's window contains exactly that: 16 cold counters, prompt line, 2 chunk-9 wrap counters,
# wrap prompt line. v1 filed the two chunk-9 wrap counters as request-0 pass-0 "presence"
# keys and reported 6 differing keys.
#
# FIXED SEMANTICS (mirrors analyze_withinboot.py:parse_counters, commit 4b691acc C8 fix):
#   * a PROMPT LINE terminates an engine request: counters before prompt line k belong to
#     request k-1;
#   * within a request the chunk number is a boot-wide counter, so a chunk number that does
#     not advance (chunk <= last seen for that gpu) starts a new pass;
#   * the stored chunk is RELATIVE to the pass's first chunk (requests starting at chunk 1
#     and chunk 9 align on their first chunk);
#   * request 0 pass 0 is the cold detector; wrap reads (request >= 1) go to a separate
#     section and never count against a cold send's pass 0.
# The window is sliced by RAW byte offsets FIRST, then NULs are stripped (elogs contain NULs).
#
# Counter tuple per key (same 6 fields as v1, plus 3 extra):
#   groups_gu, groups_dn, maxr_gu, maxr_dn, ngx_gu, ngx_dn  (the v1 comparison fields)
#   experts, helper_pairs, tokens                            (extra, reported separately)
# Diff reference = A0-r1 request 0 pass 0.
#
# TESTPREFAULT (same-boot repeats) is carried over UNCHANGED from v1: that boot logged the OLD
# timing format with NO gpu tag and ZERO MMQ lines in the whole log, so the MMQ table cannot be
# computed for it; it is compared chunk-wise on the old-format timing fields instead.
#
# Run with: /mnt/srcds/Strata/.venv/bin/python leg_prefill_counter_table_v2.py

import json, os, re, glob

ROOT = "/mnt/srcds/Strata"
RECDIR = f"{ROOT}/bench/fault-va/out/castagna-ab-window-2026-12-03/records"
LEGS = ["A0-r1","A0-r2","A1-r1","A1-r2","A2-r1","A2-r2","A3-r1","A3-r2",
        "A4-r1","A4-r2","A5-r1","A5-r2","A6-r1","A6-r2"]

# same pattern as analyze_withinboot.py:COUNTER_RE (groups 3..9 = the seven counters)
RE_MMQ = re.compile(
    r"strata prefill timing: chunk (\d+) gpu=(\d+) MMQ groups gate/up (\d+) down (\d+)"
    r" \| sum\(maxr\) gate/up (\d+) down (\d+)"
    r" \| sum\(ngx\) gate/up (\d+) down (\d+)"
    r" \| experts (\d+) blobs (\d+)")
RE_HELPER = re.compile(r"\| helper-held (\d+) pairs")
RE_TOKENS = re.compile(r"strata prefill timing: chunk (\d+) tokens (\d+)")
RE_PROMPT = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read")
# v1's looser MMQ pattern, used only to count lines the full pattern would miss
RE_MMQ_LOOSE = re.compile(
    r"strata prefill timing: chunk (\d+) gpu=(\d+) MMQ groups gate/up (\d+) down (\d+)"
    r" \| sum\(maxr\) gate/up (\d+) down (\d+) \| sum\(ngx\) gate/up (\d+) down (\d+)")
RE_OLD = re.compile(
    r"strata prefill timing: chunk (\d+) tokens (\d+) wall (\d+) ms \| "
    r"experts_host (\d+), PLE (\d+), host setup (\d+), host sync (\d+), host after (\d+)")

def read_window(elog, start, end):
    """One request's slice of the RAW log, then the nulls stripped (offsets are raw bytes)."""
    path = elog if os.path.isabs(elog) else os.path.join(ROOT, elog)
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read(end - start)
    return data.replace(b"\0", b"").decode("utf-8", "replace")

# ------------------------------------------------------------------ fixed keying (v2)

def parse_counters(text):
    """(request, pass, relative chunk, gpu) -> (groups_gu, groups_dn, maxr_gu, maxr_dn,
    ngx_gu, ngx_dn, experts, helper_pairs, tokens). Mirrors analyze_withinboot.py."""
    out, req = {}, 0
    last_chunk, pass_of, first_chunk, tokens_by_chunk = {}, {}, {}, {}
    missed = 0
    for line in text.splitlines():
        if RE_PROMPT.search(line):
            req += 1
            last_chunk, pass_of = {}, {}
            continue
        mt = RE_TOKENS.search(line)
        if mt:
            tokens_by_chunk[int(mt.group(1))] = int(mt.group(2))
            continue
        if "MMQ groups" in line and not RE_MMQ.search(line):
            missed += 1
        m = RE_MMQ.search(line)
        if not m:
            continue
        chunk, gpu = int(m.group(1)), int(m.group(2))
        p = pass_of.get(gpu, 0)
        prev = last_chunk.get(gpu)
        if prev is not None and chunk <= prev:
            p += 1
        pass_of[gpu] = p
        first_chunk.setdefault((req, p), chunk)
        rel = chunk - first_chunk[(req, p)] + 1
        last_chunk[gpu] = chunk
        vals = [int(m.group(i)) for i in range(3, 10)]        # 7 counters incl experts
        hm = RE_HELPER.search(line)
        vals.append(int(hm.group(1)) if hm else -1)
        vals.append(tokens_by_chunk.get(chunk, -1))
        out[(req, p, rel, gpu)] = tuple(vals)
    return out, missed

# ------------------------------------------------------------------ v1 raw keying (for the diff)

def parse_counters_v1_raw(text):
    """v1 keying: (gpu, absolute chunk), last line wins. Kept only to diff against v1."""
    m = {}
    for line in text.splitlines():
        mt = RE_MMQ_LOOSE.search(line)
        if mt:
            m[(int(mt.group(2)), int(mt.group(1)))] = tuple(int(mt.group(i)) for i in range(3, 9))
    return m

def primary(counters):
    """(relative chunk, gpu) -> tuple for REQUEST 0 PASS 0 (the cold detector)."""
    return {(k[2], k[3]): v for k, v in counters.items() if k[0] == 0 and k[1] == 0}

def later_passes(counters):
    """pass >= 1 of request 0 -> {(relative chunk, gpu): tuple}."""
    out = {}
    for (req, p, rel, gpu), v in counters.items():
        if req == 0 and p >= 1:
            out.setdefault(p, {})[(rel, gpu)] = v
    return out

def wrap_requests(counters):
    """request >= 1 -> {pass: {(relative chunk, gpu): tuple}}."""
    out = {}
    for (req, p, rel, gpu), v in counters.items():
        if req >= 1:
            out.setdefault(req, {}).setdefault(p, {})[(rel, gpu)] = v
    return out

M_FIELDS = ["gu_groups","dn_groups","gu_maxr","dn_maxr","gu_ngx","dn_ngx"]  # v1 comparison fields
X_FIELDS = ["experts","helper","tokens"]                                    # extra fields
O_FIELDS = ["tokens","experts_host","PLE","setup","sync","after"]           # TESTPREFAULT, wall excluded

def diffs(ref, other, fields, order, off=0):
    dk, per = [], []
    for k in sorted(set(ref) | set(other), key=order):
        a, b = ref.get(k), other.get(k)
        if a is None or b is None:
            dk.append(k)
            per.append((k, None, None, ["missing_" + ("ref" if a is None else "cmp")]))
            continue
        if a[off:off+len(fields)] != b[off:off+len(fields)]:
            fd = [fields[i] for i in range(len(fields))
                  if a[off+i] != b[off+i]]
            dk.append(k)
            per.append((k, a, b, fd))
    return dk, per

def build(elog, start, end, rx, vgroups):
    """TESTPREFAULT only: OLD format -> key (chunk, occurrence) [gpu slot by line order]."""
    m, conflicts, seen = {}, [], {}
    for ln in read_window(elog, start, end).split("\n"):
        mt = rx.search(ln)
        if not mt:
            continue
        c = int(mt.group(1))
        key = (c, seen.get(c, 0))
        seen[c] = seen.get(c, 0) + 1
        tup = tuple(int(mt.group(i)) for i in vgroups)
        if key in m and m[key] != tup:
            conflicts.append(f"CONFLICT {key}")
        m[key] = tup
    return m, conflicts

def main():
    legs = {}
    for leg in LEGS:
        js = sorted(glob.glob(f"{RECDIR}/{leg}/*.json")); assert len(js) == 1
        j = json.load(open(js[0])); r0 = j["requests"][0]
        text = read_window(j["elog"], r0["elog_start"], r0["elog_end"])
        cnt, missed = parse_counters(text)
        legs[leg] = dict(js=js[0], log=j["elog"], s=r0["elog_start"], e=r0["elog_end"],
                         sha=r0["response_sha256"], pid=j.get("mem", {}).get("engine_pid"),
                         counters=cnt, p0=primary(cnt), later=later_passes(cnt),
                         wrap=wrap_requests(cnt), v1=parse_counters_v1_raw(text),
                         missed=missed, nreq=len(j["requests"]),
                         n_mmq=len(RE_MMQ.findall(text)), n_prompt=len(RE_PROMPT.findall(text)))

    ref = legs["A0-r1"]
    print("REFERENCE A0-r1 req0:", os.path.basename(ref["log"]),
          f"window=[{ref['s']}:{ref['e']}]", f"req0-pass0 keys={len(ref['p0'])}",
          "chunks=", sorted({c for c, _ in ref["p0"]}))
    print("keying = FIXED (request terminated by prompt line; pass split on non-advancing chunk;")
    print("        chunk stored relative to pass start; req0 pass0 = cold detector)")
    print()
    print("=== WINDOW STRUCTURE PER LEG (req0 window: prompt lines / MMQ lines / req0 pass0 keys) ===")
    print(f"{'leg':7} {'json_reqs':9} {'MMQ':4} {'prompt':7} {'pass0_keys':11} {'later_passes':13} {'wrap_reqs':9} {'unmatched':9}")
    for leg in LEGS:
        L = legs[leg]
        lp = ",".join(f"p{p}:{len(v)}" for p, v in sorted(L["later"].items())) or "-"
        wr = ",".join(f"r{r}:{sum(len(v) for v in ps.values())}" for r, ps in sorted(L["wrap"].items())) or "-"
        print(f"{leg:7} {L['nreq']:9} {L['n_mmq']:4} {L['n_prompt']:7} {len(L['p0']):11} {lp:13} {wr:9} {L['missed']:9}")
    print()

    o_c = lambda k: (k[0], k[1])   # chunk-major (relative chunk first, gpu0 before gpu1)
    o_g = lambda k: (k[1], k[0])   # gpu-major (all gpu0 chunks first)
    print("=== 14-LEG TABLE — req0 pass0 vs A0-r1 req0 pass0 (FIXED keying) ===")
    print(f"{'leg':7} {'1st(chmaj)':14} {'1st(gpu-major)':15} {'n_keys':6} fields")
    allper, res = {}, {}
    for leg in LEGS:
        L = legs[leg]
        dk, per = diffs(ref["p0"], L["p0"], M_FIELDS, o_c)
        dkg, _ = diffs(ref["p0"], L["p0"], M_FIELDS, o_g)
        allper[leg] = per
        res[leg] = (dk, dkg)
        f1 = f"gpu{dk[0][1]} c{dk[0][0]}" if dk else "none"
        f2 = f"gpu{dkg[0][1]} c{dkg[0][0]}" if dkg else "none"
        fs = sorted({f for _, _, _, fd in per for f in fd})
        print(f"{leg:7} {f1:14} {f2:15} {len(dk):6} {','.join(fs) if fs else '-'}")
    print()

    print("--- per-key diff details (ref -> leg; groups/ngx/maxr on the v1 fields) ---")
    for leg in LEGS:
        per = allper[leg]
        if not per:
            print(f"{leg}: IDENTICAL (16/16 req0-pass0 keys)")
            continue
        for k, a, b, fd in per:
            if a is None or b is None:
                print(f"{leg}: gpu{k[1]} chunk{k[0]} {fd[0]}")
            else:
                d = "; ".join(f"{f}:{x}->{y}" for f, x, y in zip(M_FIELDS, a, b) if x != y)
                print(f"{leg}: gpu{k[1]} chunk{k[0]} [{d}]")
    print()

    print("--- extra fields (experts / helper_pairs / tokens) over req0 pass0 ---")
    any_x = False
    for leg in LEGS:
        dk, per = diffs(ref["p0"], legs[leg]["p0"], X_FIELDS, o_c, off=6)
        if not dk:
            continue
        any_x = True
        for k, a, b, fd in per:
            d = "; ".join(f"{f}:{x}->{y}" for f, x, y in zip(X_FIELDS, a[6:], b[6:]) if x != y)
            print(f"{leg}: gpu{k[1]} chunk{k[0]} [{d}]")
    if not any_x:
        print("none: experts, helper_pairs and tokens are identical on every req0-pass0 key of all 14 legs")
    print()

    print("=== WRAP READS (request >= 1 inside the request-0 byte window) — NOT cold pass 0 ===")
    print("These are the counters v1's raw keying filed as pass-0 presence keys.")
    any_w = False
    for leg in LEGS:
        L = legs[leg]
        if not L["wrap"]:
            continue
        any_w = True
        for r, ps in sorted(L["wrap"].items()):
            for p, kv in sorted(ps.items()):
                for (rel, gpu), v in sorted(kv.items()):
                    raw_chunks = sorted({rel})
                    print(f"{leg}: req{r} pass{p} gpu{gpu} relchunk{rel} "
                          f"[groups_gu={v[0]} groups_dn={v[1]} maxr_gu={v[2]} maxr_dn={v[3]} "
                          f"ngx_gu={v[4]} ngx_dn={v[5]} experts={v[6]} helper={v[7]} tokens={v[8]}]")
    if not any_w:
        print("none")
    print()
    print("=== LATER PASSES OF REQUEST 0 (pass >= 1: a re-prefill inside the same request) ===")
    any_lp = False
    for leg in LEGS:
        for p, kv in sorted(legs[leg]["later"].items()):
            any_lp = True
            for (rel, gpu), v in sorted(kv.items()):
                print(f"{leg}: req0 pass{p} gpu{gpu} relchunk{rel} tokens={v[8]}")
    if not any_lp:
        print("none: every leg has exactly one pass in request 0 (no re-prefill before the prompt line)")
    print()

    print("=== DIFF vs v1 (raw-chunk keying) — computed from the same windows ===")
    print("compares FOUR things per leg, not just the count and the chunk-major cell:")
    print("  n keys, chunk-major 1st cell, gpu-major 1st cell, and the differing-field set")
    print(f"{'leg':7} {'v1n':4} {'v1_chmaj':12} {'v1_gpmaj':12} {'v2n':4} {'v2_chmaj':12} {'v2_gpmaj':12} "
          f"{'fields_same':11} {'row_changed':11} why")
    changed = []
    for leg in LEGS:
        L = legs[leg]
        v1map = L["v1"]
        dk1, per1 = diffs(ref["v1"], v1map, M_FIELDS, lambda k: (k[1], k[0]))
        dkg1, perg1 = diffs(ref["v1"], v1map, M_FIELDS, lambda k: k)
        f1v = f"gpu{dk1[0][0]} c{dk1[0][1]}" if dk1 else "none"
        fgv = f"gpu{dkg1[0][0]} c{dkg1[0][1]}" if dkg1 else "none"
        dk2, dkg2 = res[leg][0], res[leg][1]
        f2v = f"gpu{dk2[0][1]} c{dk2[0][0]}" if dk2 else "none"
        fg2 = f"gpu{dkg2[0][1]} c{dkg2[0][0]}" if dkg2 else "none"
        fs1 = sorted({f for _, _, _, fd in per1 for f in fd})
        fs2 = sorted({f for _, _, _, fd in allper[leg] for f in fd})
        fields_same = fs1 == fs2
        pres1 = sorted(k for k, a, b, fd in per1 if a is None or b is None)
        why = "-"
        if (len(dk1), f1v, fgv, fs1) != (len(dk2), f2v, fg2, fs2):
            changed.append(leg)
            bits = []
            if pres1:
                bits.append("v1 presence keys " + ",".join(f"gpu{k[0]}c{k[1]}" for k in pres1)
                            + " are wrap-read counters")
            if len(dk1) != len(dk2):
                bits.append(f"n {len(dk1)}->{len(dk2)}")
            if f1v != f2v:
                bits.append(f"chmaj {f1v}->{f2v}")
            if fgv != fg2:
                bits.append(f"gpmaj {fgv}->{fg2}")
            if not fields_same:
                bits.append(f"fields {','.join(fs1)} -> {','.join(fs2)}")
            why = "; ".join(bits)
        print(f"{leg:7} {len(dk1):4} {f1v:12} {fgv:12} {len(dk2):4} {f2v:12} {fg2:12} "
              f"{'yes' if fields_same else 'NO':11} {'YES' if leg in changed else 'no':11} {why}")
    print()
    print(f"rows changed vs v1 (any of n / chmaj / gpmaj / fields): "
          f"{', '.join(changed) if changed else 'none'}")
    print()

    print("--- attribution (14 legs; requests[0] = the cold request, that leg's byte window) ---")
    for leg in LEGS:
        L = legs[leg]
        print(f"{leg:7} json={L['js'].split('/records/')[-1]} log={os.path.basename(L['log'])} "
              f"req=0 window=[{L['s']}:{L['e']}] mmq={L['n_mmq']} prompts={L['n_prompt']} "
              f"pass0_keys={len(L['p0'])} resp_sha={L['sha'][:12]} pid={L['pid']}")
    print()

    # ---------------------------------------------------------------- TESTPREFAULT (v1, unchanged)
    print("=== TESTPREFAULT same-boot sends (OLD format, 0 MMQ lines: carried over unchanged) ===")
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
