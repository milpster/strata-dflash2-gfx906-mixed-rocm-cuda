# WS0 baseline window — the champion vs itself (2026-12-05)

Adoption-plan WS0 item 3 (strata-polystrata-adoption-plan.md): the baseline lanes on the champion
config, two arms = champion vs itself for variance. Run 09:34-10:23, prod-down, parent-run.

## The tuple under test

The s1 CHAMPION TUPLE the box actually serves since the 12-03 revert of the pipe promotion:
engine 6e2b48f45d26fa20 (run/candidate-pin-20261201-upstream-ports, the dcc35064f4 build),
helper 9d16742d5f30e9c1, base config stage3-s1.json (the s1 measurement env:
STRATA_DBG_PROMPT_HELPER=1, STRATA_RPC_PROFILE=1, STRATA_PREFILL_HELPER_PIPE=0; trial-socket
wiring) with only exe/elog/cache patched per arm. Every boot: /proc shas asserted, health 200,
fill 3934 slots 7.32 GiB, the SEVEN leak vars stripped, :8009 only.

## Protocol

PER-LEG COLD BOOTS (v2): one boot per leg per arm, fresh cache dir per boot, and a
machine-asserted COLD GATE (the fresh pass must read 0 reused). The v1 single-boot run
(09:13-09:24) was CONTAMINATED and is archived in discarded-v1-singleboot/: with all four
shapes in one boot, the tg120k fresh pass reused 65,536 parked tokens and the tg200k fresh
pass's reuse count was redacted by the log redactor (SI_SECRET_...) - earlier legs' parked
conversations served the later TG legs. The stage-3 protocol (one leg per boot) is the cold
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
arms, same-day, interleaved boots. The pp8k +1.10% is the widest cell (an 8K-token read - the
shortest wall, most exposed to jitter).

## Determinism floor

Cross-arm reply shas: 6/6 MATCH (pp8k, pp80k, tg120k req0+req1, tg200k req0+req1). Identical
arms at temp 0 reproduce byte-exactly on this tuple, both the cold and the cached passes.

## Memory (per leg, the driver's mem block)

max_rss 35,818-36,690 MiB; min_avail 10,838-11,500 MiB; swap flat 1,241 MiB; VRAM card2
16,284-16,339 / card3 16,205-16,235 / nvidia0 7,775 / card4 403 MiB - symmetric across arms.

## Gates context (s1, not s3)

The plan's gate row names s3 (the promoted pipe); the 12-03 operator order reverted the pipe,
so the champion serves s1. The 12-02 stage-3 s1 references (their protocol, their day):
tg120k PP 531.3 / TG 42.8; dec144k PP 585.7 / TG 35.4. This window's cold tg120k PP 551.6
(+3.8% vs their s1) and tg200k PP 600.2 - different day, per-leg-cold boots, the s1
measurement env kept. The A/B gate for WS2 uses THIS window's numbers (same protocol as the
port A/B will use); the s3 re-target stays the operator's call (parked decision).

## Confounds (named per boot)

Both arms same-day 09:34-10:23; A boot first per shape; cards idle 700 MHz between boots
(manual dpm, printed per boot); loadavg 1.0-3.5 across the window; swap residue ~1.2 GiB
named above; the game profile not present. Prod restored + sha-verified 10:23 (champion tuple,
health 200).

## Evidence

bench/ab-v0210/rpcprof/out/ws0-baseline-20261205/ (8 leg jsons, per-boot elogs, bootcfg,
samples, analyze_passes.py, extract_cold_numbers.py); the phase driver
run-ws0-baseline-window.sh @ c344a47ba5 (v2) - v1 staging 47f40402bf + the stage3-s1 fix
f3a16f6135. The rollback tuple + the live-tested rollback command: CHAMPION.md/CHAMPION.json
@ bf0f8777b5 + 88d948ae0f (the relative-path defect found and fixed by the live test).

Operator acceptance items (the plan's WS0 row): baseline table committed here; identical-arm
variance recorded (the floor above); the rollback command tested live (on :8009 - the box
rules retire the scratch-port idea; a real one-boot test with /proc verification, CHAMPION.md).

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
THE ROLLBACK-TEST BRANCH: not created - the rollback-test work is DONE live (the 08:42-08:43
one-boot test, CHAMPION.md @ bf0f8777b5 + 88d948ae0f); its history lives on the working
branch; a separate branch would only isolate already-landed history.