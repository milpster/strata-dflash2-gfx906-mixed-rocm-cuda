# WS0 baseline window — the champion vs itself (2026-12-05)

Adoption-plan WS0 item 3 (strata-polystrata-adoption-plan.md): the baseline lanes on the champion
config, two arms = champion vs itself for variance. Run 09:34-10:23, prod-down, parent-run.

## The tuple under test

The s1 CHAMPION TUPLE the box actually serves since the 12-03 revert of the pipe promotion:
engine 6e2b48f45d26fa20 (run/candidate-pin-20261201-upstream-ports; the pin's own record
names source commit dcc35064f4 - a static claim, binary sha != commit sha, oracle R7),
helper 9d16742d5f30e9c1, base config stage3-s1.json (the s1 measurement env:
STRATA_DBG_PROMPT_HELPER=1, STRATA_RPC_PROFILE=1, STRATA_PREFILL_HELPER_PIPE=0; trial-socket
wiring) with only exe/elog/cache patched per arm. Every boot: /proc shas asserted, health 200,
fill 3934 slots 7.32 GiB, the SEVEN leak vars stripped, :8009 only. CAVEAT (oracle R3): the
leak the -u list does not cover is cwd - every bootcfg carries cwd=/mnt/srcds/Strata/v0215,
whose serve/server.py (b6463e7b, 658,051 B) is NOT prod's (run/port0218-server, cbc17be7,
685,654 B): the window measured the ENGINE PIN, not prod's server tree. v0215 is also the
tree that crash-looped 08:50-09:06 (15 boots, ready=0) before this window.

## Protocol

PER-LEG COLD BOOTS (v2): one boot per leg per arm, fresh cache dir per boot, and a
machine-asserted COLD GATE (the fresh pass must read 0 reused). The v1 single-boot run
(09:13-09:24) was CONTAMINATED and is archived in discarded-v1-singleboot/: with all four
shapes in one boot, the tg120k fresh pass reused 65,536 parked tokens and the tg200k fresh
pass reused 114,688 - both counts visible in the archived elog; NO redaction exists in that
file (byte-search: SI_SECRET/SECRET/redact/asterisk-mask = 0 hits, 9/9 judge lines
canonical; the earlier 'redacted by the log redactor' claim was FALSE and is retracted -
oracle ruling B2, 2026-12-05). Earlier legs' parked conversations served the later TG legs. The stage-3 protocol (one leg per boot) is the cold
protocol; v2 replicates it. 8 boots total, 8/8 cold gates PASS, 8/8 boot gates PASS.

## THE BASELINE TABLE (cold pass; A vs B = identical-arm run-to-run VARIANCE)

| shape  | A PP t/s | B PP t/s | dPP    | A TG t/s | B TG t/s | dTG    | gen A/B |
|--------|----------|----------|--------|----------|----------|--------|---------|
| pp8k   | 208.9    | 211.2    | +1.10% | 37.4     | 37.3     | -0.27% | 257/257 |
| pp80k  | 535.3    | 534.1    | -0.22% | 41.2     | 41.1     | -0.24% | 257/257 |
| tg120k | 551.6    | 550.4    | -0.22% | 37.4     | 37.6     | +0.53% | 495/495 |
| tg200k | 600.2    | 599.7    | -0.08% | 36.9     | 36.9     | +0.00% | 496/496 |

Cached pairs (tg shapes, req1): tg120k 41.1/41.0 t/s; tg200k 42.0/42.0 t/s; the pp shapes'
continuation passes 38.8-40.7 t/s. Generation lengths identical A-vs-B at every shape.

THE VARIANCE FLOOR (the WS2 port A/B gate basis): |dPP| <= 1.1%, |dTG| <= 0.6% on identical
arms, same-day. DESIGN CAVEATS (oracle rulings R1+R2, 2026-12-05): the boots were NOT
interleaved - A booted before B at every shape (09:36/09:38, 09:44/09:48, 09:56/10:02,
10:11/10:18), so arm and time-of-day are confounded; a monotonic drift is indistinguishable
from an arm effect. And this is an OBSERVED MAX on n=1 pair per shape, NOT a bound - no
confidence interval exists. Per-shape observed maxima: pp8k 1.10% (a 0.42 s shift on a 38.4 s
read - jitter on the least-stable cell, the shortest wall), pp80k 0.22%, tg120k 0.22%,
tg200k 0.08%. WS2 must use ALTERNATING boot order (A,B,B,A) and re-run any cell landing
inside 1.5x its own floor before calling a win.

## Determinism floor

Cross-arm reply shas: 6/6 MATCH (pp8k, pp80k, tg120k req0+req1, tg200k req0+req1). The request
was greedy (temperature 0, enable_thinking false, reasoning_effort low, no template), but the
server ran thinking anyway - level high, budget 60000, capped 256/512 (pp) and 512/1024 (tg),
'thinking budget reached' in both pp legs, finish_reason=length on pp8k. 6/6 shas still MATCH;
this is a pinned-regime baseline, NOT prod's serving regime (prod: temperature 1.0, thinking
high) - oracle ruling B3, 2026-12-05. Determinism holds within this pinned regime, both the
cold and the cached passes.

## Memory (per leg, the driver's mem block)

max_rss 35,818-36,690 MiB; min_avail 10,838-11,500 MiB; swap flat 1,241 MiB; VRAM card2
16,284-16,339 / card3 16,205-16,235 / nvidia0 7,775 / card4 403 MiB - symmetric across arms.

## Gates context (s1, not s3)

The plan's gate row names s3 (the promoted pipe); the 12-03 operator order reverted the pipe,
so the champion serves s1. The 12-02 stage-3 s1 references (their protocol, their day):
tg120k PP 531.3 / TG 42.8; dec144k PP 585.7 / TG 35.4. CAVEAT (oracle R4): that window ran a
DIFFERENT ENGINE (3efc369b, the stage3 pin) with ZERO thinking markers, so this window's
+3.8% PP = engine change + day, not protocol alone; and TG 42.8 -> 37.4 (-12.6%) is a REGIME
difference (thinking off vs on), not a regression - 42.8 is not a usable target. This window's
cold tg120k PP 551.6 and tg200k PP 600.2 - different day, per-leg-cold boots, the s1
measurement env kept. The A/B gate for WS2 uses THIS window's numbers (same protocol as the
port A/B will use); the s3 re-target stays the operator's call (parked decision).

## Confounds (named per boot)

UNDISCLOSED BOOT LOOPS before the window (oracle B4, now disclosed): (1) the STEP 2
relative-path defect caused a 19-boot respawn loop 08:30-08:39 (FileNotFoundError on the
relative STRATA_PROD_CONFIG; stopped via stop-all); (2) a 15-boot v0215 crash loop
08:50-09:06, ready=0, before the v2 driver pinned the boot path correctly.
Both arms same-day 09:34-10:23; A boot first per shape; cards idle 700 MHz between boots
(manual dpm, printed per boot); loadavg 1.0-3.5 across the window; swap residue ~1.2 GiB
named above; the game profile not present. Prod restored + sha-verified 10:23 (champion tuple,
health 200).

## Evidence

bench/ab-v0210/rpcprof/out/ws0-baseline-20261205/ (8 leg jsons, per-boot elogs, bootcfg,
samples, analyze_passes.py, extract_cold_numbers.py). EVIDENCE GAPS (oracle R5+R6): records/
is EMPTY - 9 dirs, 0 files: reply TEXT was never archived, only the shas; analyze_passes.py
is v1-ONLY (it reads the contaminated logs/CHAMP-A-engine.log) - the v2 table comes only from
extract_cold_numbers.py, whose printed header '(identical arms, temp 0)' inherits the wrong
regime label (see the determinism-floor correction above). The phase driver
run-ws0-baseline-window.sh @ c344a47ba5 (v2) - v1 staging 47f40402bf + the stage3-s1 fix
f3a16f6135. The rollback tuple + the live-tested rollback command: CHAMPION.md/CHAMPION.json
@ bf0f8777b5 + 88d948ae0f (the relative-path defect found and fixed by the live test).

Operator acceptance items (the plan's WS0 row): baseline table committed here; identical-arm
variance recorded (the floor above); the rollback command tested live (on :8009 - per
AGENTS.md 'the engine always serves on port 8009', the standing box rule that retires the
plan's scratch-port acceptance item; a real one-boot test with /proc verification, CHAMPION.md).

## Step 4 - the freeze (10:25)

THE FROZEN CONFIG (no further direct edits; all changes on branches from here):
  prod-config-champion-20261201-ports.json  sha256 e984da2a5eda191a90f1c77079c83756ffb02e3606172b108759c1cf928c7fb6
  prod-config-champion-20261130-poolfix.json sha256 2fb1af0779e8ecdaf0c91597313ae256fd0e8059df3d2257675de6375a81409b
Branches created from port-0218's tip db5bc3ab10 and pushed to the fork: port-0220,
dashboard-web, profile-save.
THE G0-PORTS FINDING: the plan's `g0-ports (already live, keep it)` branch does NOT exist
locally or on the fork - the name is stale. The G0 ports content is the promoted champion
lineage itself: `fixer/upstream-ports-20261130` @ dcc35064f4 ("rollup of the G0 phase-1 port
campaign onto carrier 7f68dd9db7"), the exact engine commit CHAMPION.json pins. Nothing to
recreate; the port campaign ledger continues from port-0218 (the 0.2.18 port lineage, tip
db5bc3ab10 - NOT a descendant of dcc35064f4; the two lineages are parallel, the A/B compares
BINARIES not git ancestry).
THE ROLLBACK-TEST BRANCH: not created - an OPERATOR-FLAGGED DEVIATION from the plan's named
branch list (oracle R9: not a self-closed item). Rationale for the operator to accept or
overturn: the rollback-test work is DONE live (the 08:42-08:43 one-boot test, CHAMPION.md @
bf0f8777b5 + 88d948ae0f); its history lives on the working branch; a one-commit branch can be
created on request if the operator wants the plan's branch set complete.