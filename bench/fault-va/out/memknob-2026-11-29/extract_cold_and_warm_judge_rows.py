#!/usr/bin/env python3
"""extract_cold_and_warm_judge_rows.py - per-request judge rows for the memknob window.

Reads each records/<arm>/*.json, slices the engine log between the record's own
per-request byte offsets, and prints the cold (request 0) and warm (request 1) rows:
prompt read, generated/tok/s, drafts accepted, decode windows and tok/window, plus the
memory block the record already carries. Read-only; writes nothing.
"""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path("/mnt/srcds/Strata")
W = ROOT / "bench/fault-va/out/memknob-2026-11-29/records"

PROMPT = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in ([\d.]+) ms \(([\d.]+) tok/s\)")
GEN = re.compile(r"(\d+) generated in ([\d.]+) ms \(([\d.]+) tok/s\)")
DRAFT = re.compile(r"drafts accepted (\d+) of (\d+)")
WIN = re.compile(r"decode timing:\s*(\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window")


# The champion_base boot's engine wrote logs/BASE.engine.log (the config was renamed after
# generation, so the record's elog path names the pre-rename name). The record's offsets are 0/0
# for that boot because the driver could not open the path it was given - the whole-file scan is
# used there and the rows are labelled RECOVERED.
ELOG_ALIAS = {"champion_base_r1": "BASE.engine.log"}


def log_path(rec, arm):
    path = pathlib.Path(rec["elog"])
    if path.is_file():
        return path
    alias = ELOG_ALIAS.get(arm)
    return (W.parent / "logs" / alias) if alias else path


def slice_text(path, start, end):
    with open(path, "rb") as f:
        if start == end:
            f.seek(0)
            blob = f.read()
        else:
            f.seek(start)
            blob = f.read(max(0, end - start))
    return blob.replace(b"\0", b"").decode("utf-8", "replace")


def main():
    arms = sys.argv[1:] or sorted(p.name for p in W.iterdir() if p.is_dir())
    for arm in arms:
        for rec_path in sorted((W / arm).glob("*.json")):
            if rec_path.name == "leg-window.json":
                continue
            rec = json.loads(rec_path.read_text())
            mem = rec.get("mem", {})
            print(f"== {arm}  wall_s={rec.get('wall_s')}  "
                  f"cached {mem.get('cached_start_mib')}->{mem.get('cached_end_mib')} MiB  "
                  f"min_avail {mem.get('min_avail_mib')}  max_swap {mem.get('max_swap_used_mib')}")
            for req in rec.get("requests", []):
                lp = log_path(rec, arm)
                recovered = req["elog_start"] == req["elog_end"]
                txt = slice_text(lp, req["elog_start"], req["elog_end"])
                if recovered:
                    # whole-file scan: the boot ran one leg, so the first prompt/gen pair is cold
                    # and the second is the warm continuation
                    gens = list(GEN.finditer(txt))
                    pick = gens[req["index"]] if len(gens) > req["index"] else None
                    txt = pick.group(0) if pick else ""
                    if req["index"] == 0:
                        pm = PROMPT.search(slice_text(lp, 0, 0))
                        txt = (pm.group(0) if pm else "") + " " + txt
                    txt += " " + (DRAFT.search(slice_text(lp, 0, 0)).group(0) if DRAFT.search(slice_text(lp, 0, 0)) else "")
                p = PROMPT.search(txt)
                g = GEN.search(txt)
                d = DRAFT.search(txt)
                w = WIN.search(txt)
                kind = "COLD" if req["index"] == 0 else "WARM"
                read = f"read {p.group(5)} tok/s ({p.group(3)} read, {p.group(4)} ms)" if p else "read n/a"
                gen = f"gen {g.group(3)} tok/s ({g.group(1)} gen, {g.group(2)} ms)" if g else "gen n/a"
                draft = f"drafts {d.group(1)}/{d.group(2)}" if d else "drafts n/a"
                win = (f"windows {w.group(1)} @ {w.group(4)} ms/window, "
                       f"{w.group(3)} tok/window, avg T {w.group(2)}") if w else "windows n/a (no DECODE_TIMING on this leg)"
                print(f"   {kind} req{req['index']} wall {req['wall_s']} s: {read}; {gen}; {draft}; {win}"
                      + ("  [RECOVERED: whole-file scan, record offsets 0/0]" if recovered else ""))


if __name__ == "__main__":
    main()
