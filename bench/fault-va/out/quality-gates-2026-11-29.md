# Quality gates 2026-11-29 — promoted prod tuple (P1) vs P0 and P2

Window: 2026-11-29 19:05-19:40 local. Prod stopped (stop-prod.sh, supervisor via state file),
VRAM drained to ~21 MB on both cards before each arm; prod restored 19:37.

## Arms

| arm | engine (sha256 prefix) | knobs |
|---|---|---|
| P0 | run/champion-pin-20261128/rpcw-hip/strata, 87d26778 | none (historical baseline) |
| P1 | run/champion-pin-20261129/rpcw-hip/strata, 6bb8a506 | STRATA_COLD_FILL=3, STRATA_POOL_READ_WINDOW=8, STRATA_RAM_BUDGET_MIB=36864 |
| P2 | same binary 6bb8a506 | none (knobs off) |

Harness: tools/quant_quality.py run, configs qqGATE-P0/P1/P2 (args identical to qqNIGHT-v0238 so
the result is era-band comparable), ids data/quant_quality/v1/set.ids.json, 4,995 scored positions
per arm, ldp-style wrapper (ROCm 6.1.0 + xnack libs). Wall: P0 4m09s, P1 14m53s (cold-fill path,
5.5-6.2 tok/s prompt read), P2 3m39s.

## Scores vs REF = BISECT-v0236.tsv

Every arm, every segment: top-1 100.00%, mean KL 0.00000, p99 KL 0.0000.

| segment | positions | PPL (all arms) | PPL ref |
|---|---|---|---|
| code | 999 | 1.999 | 1.999 |
| docs | 999 | 9.590 | 9.590 |
| english | 999 | 4.114 | 4.114 |
| multilingual | 999 | 2.687 | 2.687 |
| agent | 999 | 4.390 | 4.390 |
| all | 4995 | 3.924 | 3.924 |

Gate A (P0 vs P1) PASS: zero difference. Gate B (P1 vs P2) PASS: zero difference.
Band placement: REF and the archived era runs NIGHT-v0234, NIGHT-v0238, NIGHT-fresh are themselves
bit-identical to the same anchor, so the era band has zero spread and P1 sits inside it trivially.

## The identity finding (state plainly)

P0.tsv, P1.tsv, P2.tsv, bench/ab-v0210/quality/out/BISECT-v0236.tsv and NIGHT-v0238.tsv are
byte-identical: sha256 d6d875bc966199a2f080... (size 5,263,820 B, all five).

Checked, because identity across three binaries and a two-week-old reference is either genuine
determinism or an instrument fault:
- the tsv is written by the engine itself at STRATA_LOGPOS (src/program/generate.cpp,
  src/core/verify.cpp); there is no cache, reuse or copy path in src/include;
- the file is unlinked before each run and its line count grew live during each arm (monitored);
- the scored token at row i equals the ids file token at the segment-relative position i+1 for
  4995/4995 rows, so the file is a function of exactly this input;
- per arm the engine pid, exe sha, stderr timings and prompt throughput all differ.
Conclusion: the three arms re-scored the fixed set, and the scored numerics are unchanged by the
promotion. That is the expected shape of this change (pool read scheduling / cold fill, not
arithmetic), but the gate cannot resolve changes below logpos precision (9 dp) because the output
is bit-identical. No perturbed-input control was run: a second engine cannot co-reside with prod on
2x16 GiB cards.

## Temp-0 greedy SHA leg

sha_leg.py: 4 fixed prompts, temperature 0, max_tokens 32, 2 repeats each, hashes the reply text
(content, falling back to reasoning_content). Each arm booted through launch-prod-ud-* with the
promoted config, probed, stopped, drained.

| arm | echo | arith | code | prose |
|---|---|---|---|---|
| P0 | 4bfca41d | f891e36e | 8dc35d8c | 0854c872 |
| P1 | 4bfca41d | f891e36e | 8dc35d8c | 0854c872 |
| P2 | 4bfca41d | f891e36e | 8dc35d8c | 0854c872 |

All 12 probe sets self-identical (2/2); cross-arm divergences 0 of 4 prompts. The echo sha
4bfca41dbae022c1 is the 4bfca41d family the promotion observed; no divergent case reproduced in
this window. Caveat: an earlier P0 attempt hashed only message.content and produced empty-string
shas for three prompts (server returns the answer in reasoning_content) — probe defect, fixed, the
empty-shas are not a divergence.

## Incident in this window (reported, not hidden)

A fourth boot (P2b, a knobs-off sha leg on a de-knobbed config copy) exited
FileNotFoundError: 'bench/fault-va/out/quality-gates-20261129/prod-config-P2-knobsoff.json' — the
config path was passed relative while the engine's cwd is run/port0218-server. The pair supervisor
respawning it reached generation 12 between 19:32 and 19:37. The launcher used was
launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh; its boot label
"prod-swift15-f16kv-dflash-w4-q4_0-mixed" is a legacy log name, not the swift15 launcher family.
Loop stopped with stop-prod.sh (state-file TERM, 0 processes, VRAM drained), then prod was restored
with the correct ud launcher and absolute paths. The P2b probe never ran; P2's sha evidence is the
19:30 P2 leg, which booted the promoted config (knobs on) — i.e. P2's sha leg is a duplicate of
P1's, and only P0-vs-P1 sha evidence is independent. The P2 *score* arm (knobs off, quant_quality
wrapper) is genuine.

## Restore

pid 4172487, exe sha 6bb8a5067b8d2ae5, env COLD_FILL=3 / READ_WINDOW=8 / RAM_BUDGET=36864,
fill preflight budget 7527.2 MiB with fill-mib cap 7500, health ok
(model swift-1.5-ud-iq3xxs-managed, context 262144), one completion served (8 tokens, 21.7 tok/s).

## Caveats

n=1 per arm; run order P0 then P1 then P2 in one prod-down window; P1 is 3.6x slower on prompt
read than P0/P2 (cold-fill path) at equal scores; the era reference predates today and is
byte-identical, so it can only support "no change since 2026-11-16", not "matches an independent
implementation".

## Review addendum (oracle 5050a85a0b — final call: hand to the operator as-is, no rerun)

1. Sha-leg scope: the temp-0 probe hashes the reply's reasoning text (content is empty on this
model), truncated at 32 tokens — the 0-of-4 cross-arm result is a 32-token-prefix result, not a
full-reply one; comparable across arms and it catches the promotion's failure mode.
2. Per-quantity resolution: target logp 1e-9, but KL is 1e-5 over the top-64 only (an
approximation, not full-vocab) and PPL 1e-3 — the gate's resolving power differs per metric.
3. Existing control: 20 distinct digests among the 47 archived TSVs (F1G-P1V-1 differs from
F1G-P1V-2) — the harness discriminates when inputs differ, so the identity is not an instrument
floor.
4. Band width: 23 runs share the anchor digest (2026-11-14 to 2026-11-24), and the reference's
.seg.json diffed against P1's shows 48 identical effective args — the band is broader than one
file.
5. The 1-in-8 divergence item: same prompt, fresh boots, no preceding leg — P(0 in 6 | p=1/8) =
0.45, so tonight's 0-of-4 is no tension; the item stays open, not cleared.

Hygiene: full digest sha256 d6d875bc966199a2f080bd27ab17428cb10e5e435ae54f9e5cd55bcafac73acf; the runner (run_quality_gates.sh) reproduces
compare-ref.txt but not compare-gateA/B (those were ad-hoc invocations).
