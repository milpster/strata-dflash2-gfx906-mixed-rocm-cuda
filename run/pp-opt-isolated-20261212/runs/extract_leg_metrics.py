import json, re, sys

SERVE_LINE = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)")
DECODE_TIMING = re.compile(r"strata decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window")
BORROW_ANY = re.compile(r"(\d+) slots.*?\(([\d.]+) GiB\)")
FAIL_CLOSED = "passes the per-expert FP16 GU/Hh buffers'"
POOL_HIT = re.compile(r"pool hit (\d+) miss (\d+)")
SCAN_EVENTS = re.compile(r"scan_ins (\d+) scan_ev (\d+) \(events\)")

R = "/mnt/srcds/Strata/run/pp-opt-isolated-20261212/runs"
from pathlib import Path
for leg in sys.argv[1:]:
    rd = Path(R) / leg / "records"
    d = json.load(open(rd / "A1/leg.json"))
    engine_log = (rd / "A1/engine.log.txt").read_text(errors="replace")
    boot_log = (rd / "boot/current-boot.log").read_text(errors="replace") if (rd / "boot/current-boot.log").is_file() else ""
    serve = SERVE_LINE.search(engine_log)
    decode = DECODE_TIMING.search(engine_log)
    borrows = [l.strip()[:200] for l in boot_log.splitlines() if "prompt path borrows" in l and BORROW_ANY.search(l)]
    pool = POOL_HIT.search(engine_log)
    scan = SCAN_EVENTS.search(engine_log)
    fc = engine_log.count(FAIL_CLOSED)
    out = {
        "prompt_tokens": int(serve[1]) if serve else d.get("prompt_tokens"),
        "prompt_tok_s": float(serve[5]) if serve else None,
        "gen_tokens": int(serve[6]) if serve else d.get("completion_tokens"),
        "gen_tok_s": float(serve[8]) if serve else None,
        "draft_accept_pct": (round(100 * int(serve[9]) / int(serve[10]), 1) if serve and int(serve[10]) else None),
        "tokens_per_window": float(decode[3]) if decode else None,
        "borrow_lines_n": len(borrows),
        "borrow_example": borrows[:2],
        "borrow_gib": round(sum(float(BORROW_ANY.search(l)[2]) for l in borrows), 2),
        "pool_hit": int(pool[1]) if pool else None,
        "pool_miss": int(pool[2]) if pool else None,
        "scan_ins": int(scan[1]) if scan else None,
        "scan_ev": int(scan[2]) if scan else None,
        "fail_closed": fc,
        "window_secs": d["seconds"],
    }
    print(leg, json.dumps(out))
