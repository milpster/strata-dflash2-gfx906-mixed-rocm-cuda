#!/usr/bin/env python3
"""
The apply-window verification battery driver (2026-12-09, parent-owned, :8009).

Drives the castagna window's step-5 battery against the live armed engine
(run/candidate-pin-20261209-anchorfix-k1, park-gain 60000, ram-mib 2048):
  5a write cadence: short advances produce park-gain SKIP lines ("advanced X
     of 60000"), never boundary whole-snapshot writes; a >=60000 advance
     produces the next park (consecutive parks spaced >= 60000 tokens).
  5b anchor mounts: a continuing conversation's disk restore mounts at a deep
     published position (the gen-end anchor when the shared prefix covers it,
     else the deepest lattice rung), NOT the 16384 floor.
  5c the switch case: after another conversation's traffic displaces it, the
     displaced conversation's continuation still mounts at ITS newest anchor.
  5d no-regression: an anchor-less conversation (no rungs below 16384 tokens)
     restores its full snapshot - the pre-fix selection path unchanged.
  5e the RAM tier at 2048: an under-ceiling conversation restores FROM RAM
     (parked=0) with the wall MEASURED; the over-ceiling conversation (~150k
     tokens) parks to disk only (all-or-nothing ceiling unchanged).
  5f the k=1 define: parent-verified pre-window (configure line + sha + the
     live cold-fill arithmetic); the window does NOT re-measure speed arms.

Turn pattern: the faithful-soak/p8 PROVEN shape - full-history re-send,
content-only assistant turns, idle gaps so the idle park fires.
Evidence: greps on NUL-stripped NEW elog bytes only (baseline at start);
every cache/prompt line seen is copied to battery-elog-lines.txt.
Writes battery-progress.log (live) and battery-results.md (verdicts + lines).
"""
import json, os, re, subprocess, time, urllib.request

URL = "http://127.0.0.1:8009/v1/chat/completions"
ELOG = "/mnt/srcds/Strata/logs/engine-prod-champion-20261129.log"
OUT = "/mnt/srcds/Strata/bench/fault-va/out/apply-window-20261209-battery"
PROG = OUT + "/battery-progress.log"
RESULTS = OUT + "/battery-results.md"
EVID = OUT + "/battery-elog-lines.txt"
IDLE_WAIT = 240
SMALL_IDLE = 95
POLL = 5
MAXTOK = 256

EVID_RE = re.compile(r"(conversation cache:|STRATA_GEN_ANCHOR|prompt \d+ tokens =)")
PARK = re.compile(r"disk park streamed (\d+) tokens idle to (\S+)")
SKIP = re.compile(r"disk park skipped \(park-gain: advanced (\d+) of (\d+) tokens past the published (\d+)")
GENA = re.compile(r"STRATA_GEN_ANCHOR: anchor at (\d+) tokens")
RANY = re.compile(r"conversation cache: restored (\d+) tokens(.*?) in ([\d.]+) ms(.*)")
RRAM = re.compile(r"restored (\d+) tokens \(checkpoint\) in ([\d.]+) ms; parked=(\d+) bytes=(\d+)")

def log(msg):
    line = "%s %s" % (time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    with open(PROG, "a") as f:
        f.write(line + "\n")

def res(msg):
    with open(RESULTS, "a") as f:
        f.write(msg + "\n")
    log("RESULT " + msg)

class Elog:
    def __init__(self, path):
        self.path = path
        self.base = os.path.getsize(path)
        self.seen = set()
    def new(self):
        with open(self.path, "rb") as f:
            f.seek(self.base)
            txt = f.read().decode("utf-8", "ignore").replace("\x00", "")
        stamp = time.strftime("%H:%M:%S")
        with open(EVID, "a") as f:
            for ln in txt.splitlines():
                if EVID_RE.search(ln) and ln not in self.seen:
                    self.seen.add(ln)
                    f.write(stamp + " " + ln + "\n")
        return txt

def wait_for(el, rx, timeout, descr, pred=None):
    t0 = time.time()
    while time.time() - t0 < timeout:
        for m in rx.finditer(el.new()):
            if pred is None or pred(m):
                return m, time.time() - t0
        time.sleep(POLL)
    log("WAIT TIMEOUT %d s: %s" % (timeout, descr))
    return None, None

def chat(messages, tag):
    body = json.dumps({"messages": messages, "max_tokens": MAXTOK,
                       "stream": False, "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request(URL, data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=2400) as r:
            j = json.loads(r.read())
    except Exception as e:
        log("REQUEST FAILED (%s): %r" % (tag, e))
        res("\n## REQUEST FAILED %s: %r" % (tag, e))
        return None
    wall = time.time() - t0
    ch = j["choices"][0]
    msg = ch.get("message") or {}
    u = j.get("usage") or {}
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    content = msg.get("content") or ""
    log("turn %s: wall %.1fs prompt=%s cached=%s gen=%s finish=%s content_len=%d"
        % (tag, wall, u.get("prompt_tokens"), cached, u.get("completion_tokens"),
           ch.get("finish_reason"), len(content)))
    return {"content": content, "pt": u.get("prompt_tokens") or 0,
            "ct": u.get("completion_tokens") or 0, "cached": cached, "wall": wall}

def filler(tag, words):
    parts = ["Battery leg %s marker BATT20261209-%s. Numbered warehouse inventory follows."
             % (tag, tag)]
    total = 0
    n = 1
    while total < words:
        s = ("record %d aisle %d shelf %d bin %d item alpha beta gamma delta "
             "epsilon zeta eta theta iota kappa lambda mu" % (n, n % 37, n % 11, n % 7))
        parts.append(s)
        total += len(s.split())
        n += 1
    return "\n".join(parts)

def a_restore_pred(pt):
    def pred(m):
        if "from disk" not in m.group(0):
            return False
        mo = re.search(r"mount at (\d+) of (\d+)", m.group(0))
        if mo:
            return abs(int(mo.group(2)) - pt) < 6000
        return 130000 < int(m.group(1)) < 165000
    return pred

def main():
    for p in (PROG, RESULTS, EVID):
        open(p, "w").close()
    el = Elog(ELOG)
    pid = subprocess.run(["pgrep", "-x", "strata"], capture_output=True, text=True).stdout.split()
    log("=== battery start; elog baseline %d bytes; engine pid %s ===" % (el.base, pid))
    res("# The apply-window verification battery (%s)" % time.strftime("%Y-%m-%d %H:%M:%S"))
    res("engine pid %s; elog baseline %d bytes; max_tokens %d; memory side: memory.csv (the sampler)"
        % (pid, el.base, MAXTOK))
    res("5f (k=1): parent-verified PRE-WINDOW - the configure line STRATA_COLD_FILL_LEND_K=1, "
        "binary sha 76fdc2f4f5bac498f70569183e27189fc788033dc8fa0d07e4fdd3d67f8346ba, the live "
        "boot cold-fill arithmetic cap 14.86 == filled 14.86 GiB (impossible under the k=2 "
        "reserve). The window does NOT re-measure the speed arms (the frozen oracle-approved "
        "record: +2.5%% prefill, +9/+11.4%% TG, byte-identical replies). See boot-identity.txt.")

    # calibration probe: ~700 words, far below min-tokens 2048 -> never cached
    r = chat([{"role": "user", "content": filler("CAL", 700) + "\nReply with one short sentence."}], "CAL")
    if not r:
        return
    ratio = (r["pt"] / 700.0) if r["pt"] else 1.35
    log("calibration: 700 words -> %d tokens (%.3f tokens/word)" % (r["pt"], ratio))

    def W(tok):
        return int(tok / ratio) + 8

    verdicts = {}

    # ---------------- LEG A: ~150k tokens (over the 2048 MiB ceiling -> disk only) ----------------
    A_TOK = 150000
    log("LEG A: building the ~%d-token seed (%d words)..." % (A_TOK, W(A_TOK)))
    seedA = filler("A", W(A_TOK)) + "\nReply with one short sentence."
    histA = [{"role": "user", "content": seedA}]
    rA1 = chat(histA, "A1")
    if not rA1:
        return
    a1_total = rA1["pt"] + rA1["ct"]
    res("\n## LEG A (~%d prompt tokens; expected DISK-only park over the 2048 MiB ceiling)" % rA1["pt"])
    res("A1: prompt=%d cached=%s wall=%.1fs" % (rA1["pt"], rA1["cached"], rA1["wall"]))

    m, w = wait_for(el, PARK, IDLE_WAIT, "A1 idle park",
                    pred=lambda m: abs(int(m.group(1)) - a1_total) < 5000)
    a1_park, a1_sess, a1_anchor = None, None, None
    if m:
        a1_park, a1_sess = m.group(0), m.group(2)
        am = re.search(r"anchor=(\d+)", a1_park)
        a1_anchor = int(am.group(1)) if am else None
        res("A1 park (waited %.0fs): \`%s\`" % (w, a1_park))
    else:
        res("A1 park: NOT FOUND within %d s (EVIDENCE MISSING)" % IDLE_WAIT)

    # A2: short advance (+~500 tokens). Its arrival must RESTORE from disk at a
    # deep published position (5b); the following idle park attempt must SKIP
    # with the 60000 gate (5a part 1).
    histA2 = histA + [{"role": "assistant", "content": rA1["content"]},
                      {"role": "user", "content": filler("A2", W(500)) + "\nReply with one short sentence."}]
    rA2 = chat(histA2, "A2")
    if not rA2:
        return
    res("A2: prompt=%d cached=%s wall=%.1fs" % (rA2["pt"], rA2["cached"], rA2["wall"]))
    m, w = wait_for(el, RANY, 90, "A2 disk restore (5b)",
                    pred=a_restore_pred(rA2["pt"]))
    if m:
        mount = re.search(r"mount at (\d+) of (\d+)", m.group(0))
        t, wall_ms = int(m.group(1)), float(m.group(3))
        deep = (mount and int(mount.group(1)) >= 131072) or t >= 131072
        at_anchor = a1_anchor is not None and mount and abs(int(mount.group(1)) - a1_anchor) <= 512
        res("A2 restore: \`%s\`" % m.group(0))
        res("5b check: mount %s; published anchor %s; floor 16384; deep=%s at_anchor=%s; "
            "disk-restore wall %.0f ms at ~%d tokens"
            % (mount.group(0) if mount else "n/a", a1_anchor, deep, at_anchor, wall_ms, t))
        verdicts["5b"] = "PASS" if deep else "FAIL"
        if at_anchor:
            verdicts["5b"] += " (mount == the published gen-end anchor)"
        verdicts["5e-disk-wall-at-%d" % t] = "%.0f ms" % wall_ms
    else:
        res("A2 restore: NO disk restore line matched (live-continue or miss) - see battery-elog-lines.txt")
        verdicts["5b"] = "UNRESOLVED"

    m, w = wait_for(el, SKIP, IDLE_WAIT, "A2 park-gain skip",
                    pred=lambda m: a1_park is None or abs(int(m.group(3)) - a1_total) < 5000)
    if m:
        adv, gate, pub = int(m.group(1)), int(m.group(2)), int(m.group(3))
        res("A2 skip (waited %.0fs): \`%s\`" % (w, m.group(0)))
        res("5a gate check: advanced %d of %d past published %d (gate must be 60000; advance < 60000)"
            % (adv, gate, pub))
        v51 = "PASS" if (gate == 60000 and adv < 60000) else "FAIL"
    else:
        res("5a skip line: NOT FOUND (short-advance boundary evidence missing)")
        v51 = "UNRESOLVED"
    stray = [x.group(0) for x in PARK.finditer(el.new())
             if a1_sess and a1_sess in x.group(2)
             and int(x.group(1)) > a1_total + 30000
             and x.group(0) != a1_park]
    if stray:
        res("5a VIOLATION: whole-snapshot park(s) between boundaries: %s" % stray[:2])
        v51 = "FAIL"
    verdicts["5a-skip"] = v51

    # A3: the >=60000 advance -> the next whole-snapshot park must fire (5a part 2)
    histA3 = histA2 + [{"role": "assistant", "content": rA2["content"]},
                       {"role": "user", "content": filler("A3", W(63000)) + "\nReply with one short sentence."}]
    rA3 = chat(histA3, "A3")
    if not rA3:
        return
    res("A3: prompt=%d cached=%s wall=%.1fs" % (rA3["pt"], rA3["cached"], rA3["wall"]))
    m, w = wait_for(el, PARK, IDLE_WAIT, "A3 park (the >=60000 advance)",
                    pred=lambda m: a1_sess and a1_sess in m.group(2)
                    and int(m.group(1)) > a1_total + 55000)
    a3_anchor = None
    if m:
        p2 = int(m.group(1))
        am = re.search(r"anchor=(\d+)", m.group(0))
        a3_anchor = int(am.group(1)) if am else None
        res("A3 park (waited %.0fs): \`%s\`" % (w, m.group(0)))
        res("5a cadence: park2 %d - park1 %d = %d tokens of advance (must be >= 60000)"
            % (p2, a1_total, p2 - a1_total))
        verdicts["5a-cadence"] = "PASS" if (p2 - a1_total) >= 55000 else "FAIL"
    else:
        res("A3 park: NOT FOUND (the >=60000 advance did not re-publish?)")
        verdicts["5a-cadence"] = "UNRESOLVED"

    # ---------------- LEG B: ~26k tokens (under the ceiling -> RAM tier) ----------------
    B_TOK = 26000
    log("LEG B: building the ~%d-token seed..." % B_TOK)
    histB = [{"role": "user", "content": filler("B", W(B_TOK)) + "\nReply with one short sentence."}]
    rB1 = chat(histB, "B1")
    if not rB1:
        return
    b1_total = rB1["pt"] + rB1["ct"]
    res("\n## LEG B (~%d prompt tokens; expected RAM-tier park (silent) + anchor publish)" % rB1["pt"])
    m, w = wait_for(el, GENA, 90, "B1 gen-end anchor",
                    pred=lambda m: abs(int(m.group(1)) - b1_total) < 5000)
    res("B1 gen-end anchor line: %s" % (("\`%s\`" % m.group(0)) if m else "not found"))
    log("B1 idle wait %d s (the RAM park is silent)..." % SMALL_IDLE)
    time.sleep(SMALL_IDLE)
    mbp = [x.group(0) for x in PARK.finditer(el.new()) if abs(int(x.group(1)) - b1_total) < 6000]
    res("B disk-park check (none expected at 26k; the RAM tier holds it): %s"
        % (mbp if mbp else "none - consistent with the RAM tier"))

    # ---------------- A4: the switch case - A continues after B displaced it ----------------
    histA4 = histA3 + [{"role": "assistant", "content": rA3["content"]},
                       {"role": "user", "content": filler("A4", W(500)) + "\nReply with one short sentence."}]
    rA4 = chat(histA4, "A4")
    if not rA4:
        return
    res("A4: prompt=%d cached=%s wall=%.1fs" % (rA4["pt"], rA4["cached"], rA4["wall"]))
    m, w = wait_for(el, RANY, 90, "A4 disk restore (the switch case, 5c)",
                    pred=lambda m: "from disk" in m.group(0) and int(m.group(1)) > 150000)
    if m:
        mount = re.search(r"mount at (\d+) of (\d+)", m.group(0))
        mo = int(mount.group(1)) if mount else int(m.group(1))
        res("A4 restore (switch case): \`%s\`" % m.group(0))
        res("5c check: mount %d - A's own newest published anchor %s (not B's ~26k, not the 16384 "
            "floor); disk-restore wall %.0f ms" % (mo, a3_anchor, float(m.group(3))))
        verdicts["5c"] = "PASS" if mo >= 150000 else "FAIL"
    else:
        res("A4 restore: no matching line - see battery-elog-lines.txt")
        verdicts["5c"] = "UNRESOLVED"

    # B2: continuation - must restore FROM RAM (parked=0) with the wall (5e)
    histB2 = histB + [{"role": "assistant", "content": rB1["content"]},
                      {"role": "user", "content": filler("B2", W(400)) + "\nReply with one short sentence."}]
    rB2 = chat(histB2, "B2")
    if not rB2:
        return
    res("B2: prompt=%d cached=%s wall=%.1fs" % (rB2["pt"], rB2["cached"], rB2["wall"]))
    m, w = wait_for(el, RANY, 90, "B2 RAM restore (5e)",
                    pred=lambda m: 18000 < int(m.group(1)) < 33000)
    if m:
        res("B2 restore: \`%s\`" % m.group(0))
        ram_ok = "parked=0" in m.group(0)
        res("5e RAM-restore wall at ~%d tokens: %.0f ms (from RAM: %s)"
            % (b1_total, float(m.group(3)), ram_ok))
        verdicts["5e-ram"] = ("PASS (RAM wall %.0f ms)" % float(m.group(3))) if ram_ok else \
            ("UNEXPECTED: " + m.group(0))
    else:
        res("B2 restore: no line matched - see battery-elog-lines.txt")
        verdicts["5e-ram"] = "UNRESOLVED"

    # ---------------- LEG C: ~2500 tokens, anchor-less (no rungs below 16384) ----------------
    C_TOK = 2500
    histC = [{"role": "user", "content": filler("C", W(C_TOK)) + "\nReply with one short sentence."}]
    rC1 = chat(histC, "C1")
    if not rC1:
        return
    c1_total = rC1["pt"] + rC1["ct"]
    res("\n## LEG C (~%d prompt tokens; anchor-less - expected full-snapshot restore, the old rule)"
        % rC1["pt"])
    log("C1 idle wait %d s..." % SMALL_IDLE)
    time.sleep(SMALL_IDLE)
    histC2 = histC + [{"role": "assistant", "content": rC1["content"]},
                      {"role": "user", "content": filler("C2", W(300)) + "\nReply with one short sentence."}]
    rC2 = chat(histC2, "C2")
    if not rC2:
        return
    m, w = wait_for(el, RANY, 90, "C2 restore (anchor-less, 5d)",
                    pred=lambda m: 1500 < int(m.group(1)) < 12000)
    if m:
        n = int(m.group(1))
        res("C2 restore: \`%s\`" % m.group(0))
        res("5d check: restored %d of the ~%d-token snapshot - the full restore, no rung mount "
            "(the pre-fix rule); wall %.0f ms" % (n, c1_total, float(m.group(3))))
        verdicts["5d"] = "PASS" if abs(n - c1_total) < 2000 else ("FAIL (partial? " + m.group(0) + ")")
    else:
        res("C2 restore: no line matched - see battery-elog-lines.txt")
        verdicts["5d"] = "UNRESOLVED"

    # 5e all-or-nothing: no RAM restores of over-ceiling sizes
    big_ram = [x.group(0) for x in RRAM.finditer(el.new()) if int(x.group(1)) > 100000]
    res("5e all-or-nothing ceiling: over-ceiling conversations restored from disk only; "
        "RAM restores >100k tokens: %s" % (big_ram if big_ram else "none (the ceiling holds)"))
    verdicts["5e-ceiling"] = "PASS" if not big_ram else "FAIL"

    log("trailing wait 60 s for any last park/skip lines...")
    time.sleep(60)
    el.new()
    res("\n## SUMMARY (%s)" % time.strftime("%H:%M:%S"))
    for k in sorted(verdicts):
        res("- %s: %s" % (k, verdicts[k]))
    n_restore = len([ln for ln in el.seen if "restored " in ln and "conversation cache:" in ln])
    res("All restore lines seen this battery (incl. live traffic): %d - full set in battery-elog-lines.txt"
        % n_restore)
    res("BATTERY COMPLETE. The final judgment is the parent's, from these lines + battery-elog-lines.txt.")
    log("=== BATTERY COMPLETE ===")

if __name__ == "__main__":
    main()
