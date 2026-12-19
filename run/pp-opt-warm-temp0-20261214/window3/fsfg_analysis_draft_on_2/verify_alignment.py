#!/usr/bin/env python3
import json, os, re, struct, sys
from pathlib import Path
import numpy as np

EV = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/boundary_capture_staged_engine_draft_on_2/helper_mt_min_cpu0_retry")
OUT = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/fsfg_analysis_draft_on_2")
LEGS = ("warmup", "warm_repeat_1", "warm_repeat_2")

def log_text(name):
    return (EV / "records" / f"leg_{name}.engine-log.txt").read_bytes().replace(b"\x00", b"").decode("utf-8", "replace")

def gdn_lines(name):
    out = []
    for line in log_text(name).splitlines():
        if "strata prefill: GDN_HASH" in line:
            payload = line.split("GDN_HASH", 1)[1].split()
            out.append(payload)
    return out

def gdn_context(name):
    events = []
    timing_re = re.compile(r"strata prefill timing: (\d+) tokens,")
    chunk_re = re.compile(r"strata prefill timing: chunk (\d+) tokens (\d+)")
    cur_timing = None
    cur_chunk = None
    for line in log_text(name).splitlines():
        m = chunk_re.search(line)
        if m:
            cur_chunk = int(m.group(1))
            continue
        m = timing_re.search(line)
        if m:
            cur_timing = int(m.group(1))
            continue
        if "strata prefill: GDN_HASH" in line:
            events.append(dict(chunk=cur_chunk, timing_tokens=cur_timing))
    return events

def token_ids(name):
    return [int(x) for x in (EV / "records" / f"leg_{name}.token-ids.txt").read_text().strip().split(",")]

def read_bin(path):
    recs = []
    data = path.read_bytes()
    off = 0
    while off < len(data):
        vocab, at, p, row, oi, pick = struct.unpack("<6q", data[off:off+48])
        off += 48
        logits = np.frombuffer(data[off:off+vocab*4], "<f4")
        off += vocab*4
        recs.append(dict(vocab=vocab, at=at, p=p, row=row, output_index=oi, pick=pick, logits=logits))
    return recs

def pairwise_g(a, b):
    n = min(len(a), len(b))
    res = dict(line_counts=(len(a), len(b)), ordinals_compared=n,
               matching_ordinals=0, first_diverging_ordinal=None,
               first_diverging_hash_index=None, per_ordinal=[])
    for k in range(n):
        ha, hb = a[k], b[k]
        if ha == hb:
            res["per_ordinal"].append(dict(ordinal=k, match=True))
            continue
        idx = None
        for i in range(min(len(ha), len(hb))):
            if ha[i] != hb[i]:
                idx = i
                break
        res["per_ordinal"].append(dict(ordinal=k, match=False, first_diff_hash_index=idx,
                                       hash_counts=(len(ha), len(hb)),
                                       layer0=(ha[0] if ha else None, hb[0] if hb else None),
                                       at_first_diff=(ha[idx] if idx is not None and idx < len(ha) else None,
                                                      hb[idx] if idx is not None and idx < len(hb) else None)))
        if res["first_diverging_ordinal"] is None:
            res["first_diverging_ordinal"] = k
            res["first_diverging_hash_index"] = idx
    res["matching_ordinals"] = sum(1 for e in res["per_ordinal"] if e["match"])
    res["all_match"] = len(a) == len(b) and res["matching_ordinals"] == len(a)
    return res

def main():
    report = {}
    g = {n: gdn_lines(n) for n in LEGS}
    ctx = {n: gdn_context(n) for n in LEGS}
    report["G_structure"] = dict(
        line_counts={n: len(g[n]) for n in LEGS},
        hash_count_sequences={n: [len(h) for h in g[n]] for n in LEGS},
        hash_count_sequences_identical=[len(g["warmup"]) == len(g["warm_repeat_1"]) == len(g["warm_repeat_2"])
                                        and [len(h) for h in g["warmup"]] == [len(h) for h in g["warm_repeat_1"]]
                                        and [len(h) for h in g["warmup"]] == [len(h) for h in g["warm_repeat_2"]]],
        context_warmup_first10=ctx["warmup"][:10],
        context_warmup_last5=ctx["warmup"][-5:],
        context_counts={n: len(ctx[n]) for n in LEGS},
        context_sequences_identical=[ctx[a] == ctx[b] for a, b in (("warmup","warm_repeat_1"), ("warm_repeat_1","warm_repeat_2"))],
    )
    report["G_pairwise"] = {
        "warm_repeat_1_vs_warm_repeat_2": pairwise_g(g["warm_repeat_1"], g["warm_repeat_2"]),
        "warmup_vs_warm_repeat_1": pairwise_g(g["warmup"], g["warm_repeat_1"]),
        "warmup_vs_warm_repeat_2": pairwise_g(g["warmup"], g["warm_repeat_2"]),
    }
    first = report["G_pairwise"]["warm_repeat_1_vs_warm_repeat_2"]
    report["G_first_line_layer0_check"] = dict(
        r1_line0_layer0=g["warm_repeat_1"][0][0] if g["warm_repeat_1"] else None,
        r2_line0_layer0=g["warm_repeat_2"][0][0] if g["warm_repeat_2"] else None,
        r1_line0_layer1=g["warm_repeat_1"][0][1] if g["warm_repeat_1"] else None,
        r2_line0_layer1=g["warm_repeat_2"][0][1] if g["warm_repeat_2"] else None,
    )

    fl = {i: np.frombuffer((EV / "records" / f"first-logits.{i}").read_bytes(), "<f4") for i in range(3)}
    recs = read_bin(EV / "records" / "second-token-logits.bin")
    toks = {n: token_ids(n) for n in LEGS}
    report["F_alignment"] = dict(
        argmax={f".{i}": int(np.argmax(fl[i])) for i in range(3)},
        leg_token1={n: toks[n][1] for n in LEGS},
        argmax_matches_leg_token1={f".{i}": bool(int(np.argmax(fl[i])) == toks[LEGS[i]][1]) for i in range(3)},
        bitwise_equal_to_bin_record={f".{i}": bool(fl[i].tobytes() == recs[i]["logits"].tobytes()) for i in range(3)},
        mtimes={f".{i}": (EV / "records" / f"first-logits.{i}").stat().st_mtime for i in range(3)},
        sizes={f".{i}": (EV / "records" / f"first-logits.{i}").stat().st_size for i in range(3)},
    )
    report["S_alignment"] = dict(
        record_count=len(recs),
        headers=[{k: r[k] for k in ("at","p","row","output_index","pick","vocab")} for r in recs],
        headers_match_where_expected={
            "at": recs[0]["at"] == recs[1]["at"] == recs[2]["at"],
            "p": recs[0]["p"] == recs[1]["p"] == recs[2]["p"],
            "row": recs[0]["row"] == recs[1]["row"] == recs[2]["row"],
            "output_index": recs[0]["output_index"] == recs[1]["output_index"] == recs[2]["output_index"],
        },
        pick_matches_leg_token1={LEGS[i]: bool(recs[i]["pick"] == toks[LEGS[i]][1]) for i in range(3)},
        output_index_is_1=[r["output_index"] == 1 for r in recs],
    )
    spec = (EV / "records" / "spec-trace.txt").read_text(errors="replace").splitlines()
    requests = []
    cur = None
    for line in spec:
        f = line.split()
        if not f:
            continue
        if f[0] == "#":
            cur = dict(marker=line, rounds=[])
            requests.append(cur)
        elif f[0] == "R" and cur is not None:
            emitted = [x for x in line.split("|")[-1].split() if x]
            cur["rounds"].append(dict(p=int(f[1]), T=int(f[2]), a=int(f[3]), emitted=emitted))
    report["spec_trace"] = dict(
        request_count=len(requests),
        first_rounds=[r["rounds"][0] if r["rounds"] else None for r in requests],
        round_counts=[len(r["rounds"]) for r in requests],
        round1_emits_leg_token1={
            LEGS[i]: bool(requests[i]["rounds"][0]["emitted"] and requests[i]["rounds"][0]["emitted"][0] == toks[LEGS[i]][1])
            for i in range(min(3, len(requests)))},
        round1_p=[r["rounds"][0]["p"] for r in requests],
        round2_emits=[r["rounds"][1]["emitted"][0] if len(r["rounds"]) > 1 and r["rounds"][1]["emitted"] else None for r in requests],
    )
    (OUT / "alignment_findings.json").write_text(json.dumps(report, indent=1))

    print("G line counts:", report["G_structure"]["line_counts"])
    print("G hash-count sequences identical:", report["G_structure"]["hash_count_sequences_identical"])
    print("G context sequences identical:", report["G_structure"]["context_sequences_identical"])
    print("G context warmup first 10:", report["G_structure"]["context_warmup_first10"])
    print("G pairwise r1_vs_r2: all_match=", first["all_match"], "matching", first["matching_ordinals"], "/", first["ordinals_compared"])
    print("G first diverging ordinal r1_vs_r2:", first["first_diverging_ordinal"], "hash idx:", first["first_diverging_hash_index"])
    print("G first-line layer0/1 r1 vs r2:", report["G_first_line_layer0_check"])
    w1 = report["G_pairwise"]["warmup_vs_warm_repeat_1"]
    print("G pairwise warmup_vs_r1: all_match=", w1["all_match"], "matching", w1["matching_ordinals"], "/", w1["ordinals_compared"], "first div ordinal", w1["first_diverging_ordinal"], "hash idx", w1["first_diverging_hash_index"])
    print("F argmax:", report["F_alignment"]["argmax"], "leg token1:", report["F_alignment"]["leg_token1"], "match:", report["F_alignment"]["argmax_matches_leg_token1"])
    print("F bitwise == S record:", report["F_alignment"]["bitwise_equal_to_bin_record"])
    print("F mtimes:", report["F_alignment"]["mtimes"])
    print("S headers:", report["S_alignment"]["headers"])
    print("S headers match:", report["S_alignment"]["headers_match_where_expected"])
    print("S pick == leg token1:", report["S_alignment"]["pick_matches_leg_token1"])
    print("spec-trace requests:", report["spec_trace"]["request_count"], "round1 p:", report["spec_trace"]["round1_p"], "round counts:", report["spec_trace"]["round_counts"])
    print("spec round1 emits leg token1:", report["spec_trace"]["round1_emits_leg_token1"])
    print("spec round2 emits:", report["spec_trace"]["round2_emits"])
    return 0

sys.exit(main())
