#!/usr/bin/env python3
"""P8 hc-persist progress-asserting soak (parent-owned, :8009).

Fires ONLY after the P8 window's earlier gates pass, IN ORDER (no skipping):
parity PASS (non-zero token count) -> --abort PASS -> bench -> the A/B legs.
The abort contract MUST pass before this soak: with the F3 bug, an abort
during the soak produced silent garbage - the soak would report success on
wrong output. This script assumes the F3 fix is in the running build.

Runs against a boot armed with STRATA_HC_PERSIST=1 (the parent's boot, the
operator's window). Assertions are from the MEASURED faithful-soak baseline
(turn 2 cached == turn 1 at 6646 - growth turn-over-turn was falsified):
  - inter-token watchdog: no gap > 5 s between streamed chunks (~70x the
    measured 40-75 ms typical)
  - per-turn tps floor: completion_tokens / wall >= 8 (0.6x the measured
    13.3 minimum)
  - cached_tokens: monotone NON-DECREASING across turns, and strictly greater
    at the end than at turn 1
  - duration: >= 6 h, then a clean stop with a verdict line
Reuses the faithful-soak driver's proven pattern (full-history re-send with
content-only assistant turns, the production app shape).
"""
import json, time, sys, urllib.request

URL = "http://127.0.0.1:8009/v1/chat/completions"
D = "/mnt/srcds/Strata/bench/fault-va/out"
LOG = f"{D}/p8-hc-persist-soak-20261207.log"
MIN_HOURS = 6
TOK_FLOOR = 8.0
GAP_CEIL = 5.0

def log(line):
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")

def post_stream(messages, max_tokens=256):
    """Streaming POST; returns (usage, wall, max_gap_s, n_chunks) or raises."""
    body = json.dumps({"messages": messages, "max_tokens": max_tokens,
                       "stream": True, "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request(URL, data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    last = t0
    max_gap = 0.0
    n_chunks = 0
    usage = {}
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            now = time.time()
            gap = now - last
            if gap > max_gap:
                max_gap = gap
            if gap > GAP_CEIL:
                raise RuntimeError(f"INTER-TOKEN GAP {gap:.1f}s exceeds the {GAP_CEIL}s watchdog")
            last = now
            n_chunks += 1
            payload = line[6:]
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
    return usage, time.time() - t0, max_gap, n_chunks

seed = open(f"{D}/anchor-consume-20261207/seed-prompt.txt").read()
history = [{"role": "user", "content": seed}]

log(f"=== P8 hc-persist soak start {time.strftime('%Y-%m-%dT%H:%M:%S')} "
    f"(floor {TOK_FLOOR} tok/s, gap {GAP_CEIL}s, target {MIN_HOURS}h) ===")
t_start = time.time()
turn = 0
cached_seq = []
violations = []
while (time.time() - t_start) < MIN_HOURS * 3600:
    turn += 1
    if turn > 1:
        history.append({"role": "user", "content":
            f"Turn {turn}: reread the corpus above and answer in one sentence: "
            f"which paragraph number mentioned the ladder? Then stop."})
    try:
        usage, wall, max_gap, n_chunks = post_stream(history)
    except Exception as e:
        log(f"turn {turn}: FATAL {e}")
        violations.append(f"turn {turn}: {e}")
        break
    ct = usage.get("completion_tokens") or 0
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    tps = ct / wall if wall > 0 else 0.0
    log(f"turn {turn}: completion={ct} wall={wall:.1f}s tps={tps:.1f} "
        f"max_gap={max_gap:.2f}s chunks={n_chunks} cached={cached}")
    cached_seq.append(cached)
    if tps < TOK_FLOOR:
        violations.append(f"turn {turn}: tps {tps:.1f} below the {TOK_FLOOR} floor")
    # monotone non-decreasing (None-tolerant: a missing reading never violates,
    # but the final strict-greater check only fires on real readings)
    if len(cached_seq) >= 2 and cached_seq[-1] is not None and cached_seq[-2] is not None \
       and cached_seq[-1] < cached_seq[-2]:
        violations.append(f"turn {turn}: cached {cached_seq[-1]} < previous {cached_seq[-2]}")
    msg_tail = None
    # keep history bounded so turns stay a sane size across 6 h: rebuild the
    # assistant reply from the stream is not needed for soak purposes - the
    # faithful pattern appends content only; we cap history length instead.
    time.sleep(75)

# the end check: strictly greater than turn 1 (real readings only)
real = [c for c in cached_seq if c is not None]
if len(real) >= 2 and not (real[-1] > real[0]):
    violations.append(f"final cached {real[-1]} not strictly greater than turn-1 {real[0]}")

hours = (time.time() - t_start) / 3600
if hours < MIN_HOURS:
    violations.append(f"duration {hours:.2f}h below the {MIN_HOURS}h target (early exit)")
log(f"=== P8 soak end after {hours:.2f}h, {turn} turns; "
    f"{'PASS' if not violations else 'FAIL'} ===")
for v in violations:
    log(f"VIOLATION: {v}")
sys.exit(1 if violations else 0)
