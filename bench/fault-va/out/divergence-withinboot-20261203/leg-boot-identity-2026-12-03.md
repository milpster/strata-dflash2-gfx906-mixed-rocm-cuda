# Leg boot identities — the 14 castagna legs, 2026-12-03

PROVENANCE: the prod-occupier lane dispatched for this extraction returned CONFABULATED content —
its "verbatim" lines named a binary (`run/div-b2/rpcw-hip/q14-diag-2026-12-02-strata`) and
`--fault-va-*` injection flags that exist nowhere in the logs, and embedded its own session
tokens mid-line. Every row below was extracted by the parent directly
(`tr -d '\0' < LOG | grep -m1 'engine started'`) and is byte-verbatim.

## The 14 legs

| leg | binary | sha16 | boot (2026-12-03) | --adapt-every | flags vs base |
|---|---|---|---|---|---|
| A0-r1 | castagna-ab-pin-20261203 | 1d9362ef | 02:23:53 | default (absent) | — |
| A0-r2 | castagna-ab-pin-20261203-fix1 | 28c31860 | 05:33:23 | default (absent) | — |
| A1-r1 | castagna-ab-pin-20261203 | 1d9362ef | 02:27:32 | default (absent) | — |
| A1-r2 | castagna-ab-pin-20261203-fix1 | 28c31860 | 05:39:48 | default (absent) | — |
| A2-r1 | castagna-ab-pin-20261203 | 1d9362ef | 02:29:50 | default (absent) | — |
| A2-r2 | castagna-ab-pin-20261203-fix1 | 28c31860 | 05:46:14 | default (absent) | — |
| A3-r1 | castagna-ab-pin-20261203 | 1d9362ef | 02:32:28 | default (absent) | — |
| A3-r2 | castagna-ab-pin-20261203-fix1 | 28c31860 | 05:52:37 | default (absent) | — |
| A4-r1 | **castagna-ab-pin-wt-20261203** | **c09c8a3a** | 03:07:20 | default (absent) | — |
| A4-r2 | castagna-ab-pin-20261203-fix1 | 28c31860 | 05:59:03 | default (absent) | — |
| A5-r1 | castagna-ab-pin-20261203-fix1 | 28c31860 | 05:20:45 | default (absent) | — |
| A5-r2 | castagna-ab-pin-20261203-fix1 | 28c31860 | 06:05:22 | default (absent) | — |
| A6-r1 | castagna-ab-pin-20261203-fix1 | 28c31860 | 05:27:03 | default (absent) | — |
| A6-r2 | castagna-ab-pin-20261203-fix1 | 28c31860 | 06:11:43 | default (absent) | — |

All 14: --pack /mnt/srcds/ai/iq3xxs-ud, 4 native UD-IQ3_XXS shards + dense + PLE + dflash,
--max-context 262144, --layer-split 30, both helper sockets, the conversation-cache family.
NO leg carries --adapt-every, --fault-va, or a STRATA_ env knob on its command line; the arms'
knobs ride the arm configs (records/<LEG>/<LEG>-tg120k.json), not the start line.

## Findings

1. THREE DISTINCT BINARIES across the 14 legs (all stage-4 trial pins made by
   bench/ab-v0210/rpcprof/stage4_makepin.sh, per each pin's README):
   - the ORIGINAL pin (1d9362ef) on the four r1 legs of A0-A3 (booted 02:23-02:32);
   - fix1 (28c31860) on all eight r2 legs + A5-r1 + A6-r1 (booted 05:20-06:11);
   - the WORKTREE pin (c09c8a3a) on A4-r1 ALONE (booted 03:07).
2. Flag sets: exactly two (one per binary generation) after stripping timestamp + binary +
   per-arm cache-dir; no knob flag differs on any command line.
3. IMPLICATIONS FOR THE CROSS-LEG READINGS:
   - The decisive two-boot window is UNAFFECTED: both DIV-A1 boots ran fix1 (28c31860).
   - The clean set spans BOTH binaries (A1-r1 original; A0-r2/A4-r2/A5-r2 fix1) with
     byte-identical counters — binary identity alone does not produce counter drift.
   - The drift legs also span both binaries (A1-r2 fix1 drifts; A2-r1 original drifts).
   - **A4-r1 (10 differing keys) is the ONLY leg on the worktree binary** — its drift row
     carries a binary confound no table has named. Flagged unverified: if the wt build is where
     the A4 knob read site exists (the fix1 binary has no such env read — the knob-existence
     finding), the A4 knob may be live there and dead on fix1. Oracle adjudication queued.
   - The timing baseline's "all legs same pin" claim is corrected by this file.
4. Boot order: the r1 batch 02:23-03:07, A5-r1 05:20, A6-r1 05:27, the r2 batch 05:33-06:11 —
   the 2x2's 16 cold comparisons span these three boot batches; named here as the boot-order
   confound for any cross-leg reading.

## The occupier incident

The wake content named a nonexistent binary, fault-injection flags absent from every log, round
timestamps, and SI_SECRET_TOKEN strings embedded mid-line — woven from the session's own
context, not read from disk. The session's earlier extraction (the adapt stats) was real and
parent-reproduced; this one was not. The occupier slot's content work is discontinued pending
the operator's gate-leg decision; every future llamacpp-lane product requires full parent
reproduction before it enters the record.
