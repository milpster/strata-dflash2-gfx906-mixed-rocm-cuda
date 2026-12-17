#!/usr/bin/env python3
"""Acknowledge one FAULT-VALIDATION boot's legs from their own elog slices (runbook Phase 2e).

usage: .venv/bin/python bench/fault-va/fv_ack.py <KEY> [--json]

For every record in out/fault-val/records/<KEY>/ it reads the bytes elog_start..elog_end of the
engine log and prints: the leg's judge line(s) (strata serve: prompt ...), the park/restore lines,
any 'disk restore skipped', gen_tok/gen_tps of the leg's own request, and free VRAM per card
(16368 - mem.max_vram_mib.cardN). It never edits a record.
"""
import json, os, re, sys

W = "/mnt/srcds/Strata/bench/fault-va/out/fault-val"
JUDGE = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([0-9.]+) tok/s\), (\d+) generated in (\d+) ms \(([0-9.]+) tok/s\)")

def main():
    key = sys.argv[1]
    rdir = os.path.join(W, "records", key)
    out = []
    for name in sorted(os.listdir(rdir)):
        if not name.endswith(".json"):
            continue
        rec = json.load(open(os.path.join(rdir, name)))
        elog = rec["elog"] if os.path.isabs(rec["elog"]) else os.path.join("/mnt/srcds/Strata", rec["elog"])
        with open(elog, "rb") as f:
            f.seek(rec["elog_start"]); blob = f.read(max(0, rec["elog_end"] - rec["elog_start"]))
        text = blob.decode("utf-8", "replace").replace("\x00", "\n")
        judges = [JUDGE.match(l.strip()) for l in text.splitlines() if "strata serve: prompt" in l]
        judges = [m.groups() for m in judges if m]
        parks = [l.strip() for l in text.splitlines() if "disk park streamed" in l or "parked to disk only" in l]
        restores = [l.strip() for l in text.splitlines() if "restored " in l and "tokens from disk" in l]
        skipped = [l.strip() for l in text.splitlines() if "disk restore skipped" in l]
        mem = rec.get("mem", {})
        vram = mem.get("max_vram_mib", {})
        free = {c: 16368 - v for c, v in vram.items() if c.startswith("card")}
        row = {
            "record": name, "leg": rec["leg"], "kind": rec["kind"], "wall_s": rec["wall_s"],
            "requests": len(rec["requests"]),
            "judges": [{"prompt": int(j[0]), "reused": int(j[1]), "read_ms": int(j[3]), "pp_tps": float(j[4]),
                        "gen": int(j[5]), "gen_ms": int(j[6]), "tg_tps": float(j[7])} for j in judges],
            "parks": len(parks), "restores": restores, "skipped": skipped,
            "mem": {k: mem.get(k) for k in ("max_rss_mib", "min_avail_mib", "max_swap_used_mib")},
            "max_vram_mib": vram, "free_mib": free,
            "engine_sha256": rec.get("engine_sha256"),
        }
        out.append(row)
        print(f"== {name}  leg={rec['leg']} kind={rec['kind']} wall={rec['wall_s']:.0f}s reqs={len(rec['requests'])}")
        for j in row["judges"]:
            print(f"   judge: prompt={j['prompt']} reused={j['reused']} pp={j['pp_tps']} tok/s gen={j['gen']} tg={j['tg_tps']} tok/s")
        for l in restores: print("   RESTORE:", l[:200])
        print(f"   parks={row['parks']} skipped={len(skipped)} free_mib={free} max_rss={mem.get('max_rss_mib')} min_avail={mem.get('min_avail_mib')} swap={mem.get('max_swap_used_mib')}")
        for l in skipped: print("   SKIPPED:", l[:200])
    if "--json" in sys.argv:
        p = os.path.join(W, "logs", f"{key}-ack.json")
        json.dump(out, open(p, "w"), indent=1)
        print("wrote", p)

if __name__ == "__main__":
    main()
