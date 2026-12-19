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
  - cached_tokens: monotone NON-DECREASING within each conversation arc,
    and strictly greater at each arc's end than that arc's turn 1
  - duration: >= 6 h, then a clean stop with a verdict line

Shape: the faithful-soak driver's proven pattern (full-history re-send with
content-only assistant turns, the production app shape), run in ARCS - a
fresh history every ARC_TURNS turns, the way real apps start new chats.
Without arcs a 6 h run would overflow the context (the seed alone is ~24k
tokens); each arc start also exercises the disk-park remount path.
"""
import json, time, sys, urllib.request

URL = "http://127.0.0.1:8009/v1/chat/completions"
D = "/mnt/srcds/Strata/bench/fault-va/out"
LOG = f"{D}/p8-hc-persist-soak-20261207.log"
MIN_HOURS = 6
TOK_FLOOR = 8.0
GAP_CEIL = 5.0
ARC_TURNS = 20

def log(line):
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")

def post_stream(messages, max_tokens=256):
    """Streaming POST; returns (usage, wall, max_gap_s, n_chunks, content) or raises."""
    body = json.dumps({"messages": messages, "max_tokens": max_tokens,
                       "stream": True, "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request(URL, data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    last = t0
    max_gap = 0.0
    n_chunks = 0
    usage = {}
    content_parts = []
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
            for ch in obj.get("choices") or []:
                delta = (ch.get("delta") or {}).get("content")
                if delta:
                    content_parts.append(delta)
    return usage, time.time() - t0, max_gap, n_chunks, "".join(content_parts)

seed = open(f"{D}/anchor-consume-20261207/seed-prompt.txt").read()

log(f"=== P8 hc-persist soak start {time.strftime('%Y-%m-%dT%H:%M:%S')} "
    f"(floor {TOK_FLOOR} tok/s, gap {GAP_CEIL}s, target {MIN_HOURS}h, arcs of {ARC_TURNS}) ===")
t_start = time.time()
turn = 0
arc = 0
arc_turn = 0
cached_arc = []
violations = []

def arc_end_checks():
    """End-of-arc: strictly greater than the arc's turn 1 (real readings only)."""
    real = [c for c in cached_arc if c is not None]
    if len(real) >= 2 and not (real[-1] > real[0]):
        violations.append(f"arc {arc}: final cached {real[-1]} not strictly greater "
                         f"than the arc's turn-1 {real[0]}")

while (time.time() - t_start) < MIN_HOURS * 3600:
    if arc_turn == 0:
        if arc > 0:
            arc_end_checks()
        arc += 1
        cached_arc = []
        history = [{"role": "user", "content": seed}]
    turn += 1
    arc_turn += 1
    if arc_turn > 1:
        history.append({"role": "user", "content":
            f"Turn {arc_turn} of arc {arc}: reread the corpus above and answer in one "
            f"sentence: which paragraph number mentioned the ladder? Then stop."})
    try:
        usage, wall, max_gap, n_chunks, content = post_stream(history)
    except Exception as e:
        log(f"turn {turn} (arc {arc}.{arc_turn}): FATAL {e}")
        violations.append(f"turn {turn}: {e}")
        break
    ct = usage.get("completion_tokens") or 0
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    tps = ct / wall if wall > 0 else 0.0
    log(f"turn {turn} (arc {arc}.{arc_turn}): completion={ct} wall={wall:.1f}s "
        f"tps={tps:.1f} max_gap={max_gap:.2f}s chunks={n_chunks} cached={cached}")
    cached_arc.append(cached)
    if tps < TOK_FLOOR:
        violations.append(f"turn {turn}: tps {tps:.1f} below the {TOK_FLOOR} floor")
    if len(cached_arc) >= 2 and cached_arc[-1] is not None and cached_arc[-2] is not None \
       and cached_arc[-1] < cached_arc[-2]:
        violations.append(f"turn {turn}: cached {cached_arc[-1]} < previous {cached_arc[-2]}")
    # the faithful app: the assistant turn carries CONTENT ONLY in history
    history.append({"role": "assistant", "content": content})
    if arc_turn >= ARC_TURNS:
        arc_turn = 0   # next iteration starts a fresh arc
    time.sleep(75)

if arc_turn != 0:
    arc_end_checks()   # the loop can end mid-arc on the duration boundary
hours = (time.time() - t_start) / 3600
if hours < MIN_HOURS:
    violations.append(f"duration {hours:.2f}h below the {MIN_HOURS}h target (early exit)")
log(f"=== P8 soak end after {hours:.2f}h, {turn} turns in {arc} arcs; "
    f"{'PASS' if not violations else 'FAIL'} ===")
for v in violations:
    log(f"VIOLATION: {v}")
sys.exit(1 if violations else 0)
