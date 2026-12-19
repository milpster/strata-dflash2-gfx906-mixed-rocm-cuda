# seam re-pin window, 2026-11-29 - PROMOTION FAILED, ROLLED BACK

Operator-confirmed promotion of the answer_room seam tuple (engine 4eac3718). Window ran the 15:26
promotion's pattern: stop, boot, identity, sanity row. **The sanity row faulted (#879 non-finite
logits twice) and the window rolled back to champion-pin-20261129.** CHAMPION.md/CHAMPION.json are
NOT repointed.

## Verdict

| phase | result |
|---|---|
| boot of the seam pin | OK: engine pid 1465554, sha 4eac3718, healthy 23:23:08, fill cap 7500 of 7527.2 budget, COLD_FILL=3, READ_WINDOW=8 |
| completion probe | OK: content `ready`, 28 completion tokens, 100 chars reasoning |
| sanity row (dec144k cold+warm, tg 1024, thinking-off template) | **FAILED: 503, #879 twice; cold read 143865 tokens at 563.4 tok/s (255331 ms), 0 generated** |
| rollback | executed: stop 23:35, boot predecessor 23:35:32, healthy 23:36:42 |
| champion now serving | pid 2081639, sha 6bb8a506, fill cap 7500 / 3934 slots, health ok, probe `ready` |

## The fault, in the engine's own words

```
strata serve: non-finite logits (#879) in a prompt window at position 143858 (row 0): its tokens are not emitted, the request ends (DONE nonfinite) ...
strata serve: non-finite logits (#879) context: host available 13.1 GiB, swap in use 4.4 GiB of 192.0, 213 MiB of VRAM free at the request's start, 0 expert pairs file-served
strata serve: after non-finite logits (#879): dropped the live session, 6 checkpoints, ...
strata serve: prompt 143865 tokens = 0 reused + 143858 of 143865 read in 250950 ms (573.3 tok/s), 0 generated in 0 ms, 6 checkpoints (cancelled)
strata serve: non-finite logits (#879) in a first decode window at position 143864 (row 0): ... 69 MiB of VRAM free
strata serve: prompt 143865 tokens = 0 reused + 143865 read ... in 255331 ms (563.4 tok/s), 0 generated in 58 ms
```

Server side, twice: `the engine's logits became non-finite again on the retry (#879): the request
ends with an error` -> `503: the model's output became non-finite (NaN) twice in a row (#879); the
engine has dropped its cached state`. Driver exit 1; no record was written past the 503.

## Speed, against the promoted champion's sanity row

| row | prompt tokens | read | read wall | generated | wall |
|---|---|---|---|---|---|
| champion sanity1, 15:26 | 143865 | 566.7 tok/s | 253.85 s | 795 | 281.73 s |
| seam1, 23:23 | 143865 | **563.4 tok/s** | **255.33 s** | **0 (fault)** | n/a |

Read rate and read wall are inside 1 % of the champion's row. The failure is not a speed regression;
it is a **non-finite logits fault after the prompt read**, on both the first attempt and the
engine's retry, at the same end-of-prompt position (143858 / 143864). The champion generated 795
tokens from the identical prompt position at 15:26 in this same log.

## Identity, seam boot (23:21:52-23:23:08)

| item | value |
|---|---|
| engine pid / sha | 1465554 / `4eac3718994e24bac8f272fedd6e1933a9078ac7863cd0078d31674b76a70c42` (from /proc/<pid>/exe) |
| config | prod-config-champion-20261129-seam.json, exe = run/champion-pin-20261129-seam/rpcw-hip/strata |
| helper fill | preflight budget 7527.2 MiB, `fill-mib cap 7500`, 3934 slots (7.32 GiB) |
| knobs | STRATA_COLD_FILL=3, STRATA_POOL_READ_WINDOW=8, STRATA_RAM_BUDGET_MIB=36864, STRATA_SWAPIN_DEPTH=64 |
| prompt path | `the prompt path borrows 4024 CUDA0 cache slots (7.45 GiB)`; CUDA1 borrows 3752 of 5410 |
| sampling | config defaults temperature=1.0, top_k=20, top_p=0.95 (as the champion) |

## Rollback (executed, ROLLBACK.txt path A)

| step | time | detail |
|---|---|---|
| stop-prod.sh | 23:35 | TERM supervisor 1463238, 0 strata prod processes remain |
| VRAM drain | 23:35:21 | 21.8 MB used, DRAINED |
| boot | 23:35:32 | STRATA_PROD_BIN=run/champion-pin-20261129, CONFIG=prod-config-champion-20261129.json, fill 7500 |
| healthy | 23:36:42 | engine pid 2081639, sha `6bb8a506` |
| verify | 23:37 | fill cap 7500 / 3934 slots, COLD_FILL=3, READ_WINDOW=8, probe content `ready` (28 tokens) |

## Memory

No driver memory record: the request 503'd before `ab9_driver` could write one. The engine's own
#879 context lines give the pressure at the fault: host available 13.1-13.2 GiB, swap in use 4.4 GiB
of 192.0, VRAM free 213 MiB (prompt-window attempt) then 69 MiB (decode-window attempt) at the
request's start. The champion's 15:26 row ran with min_avail 9267 MiB / max_swap 4414 MiB, so the
memory envelope was comparable.

## Caveats

- **The fault is unexplained and must not be read as unrelated to the seam.** The seam's own six
  signals were measured on a forced-budget arm; the natural 144k wrap event remains unreproduced.
  This row is thinking-off and would not exercise the seam at all, so the fault sits on the *shared*
  decode path, not on the seam's continuation path - but a fault on a fresh boot of the candidate
  binary blocks promotion until it is understood.
- The row was not re-attempted on the seam binary after the 503: the window's rule is rollback on
  fault, and the engine had already dropped its cached state. A diagnostic window on the seam binary
  (repeat the thinking-off 143865 read, with #879 instrumentation) is the next step if the promotion
  is retried.
- The sanity probe is the standing instrument and compares truncated thinking (the known defect of
  that probe); it reported identical output twice, before the fault window's end.
- CHAMPION.md/CHAMPION.json still point at run/champion-pin-20261129 + prod-config-champion-20261129.json
  (engine 6bb8a506), which is what is serving.
- Nothing was pushed; the promotion commit is only this record.

## Files

`bench/fault-va/out/seam-repin-2026-11-29/`: `sanity_row_seam.sh` (the driver that ran),
`records/seam1/leg-window.json` (exit 1, engine sha 4eac3718), `logs/seam1-dec144k.json` (the 503
traceback), `logs/seam1-probe.json`, `logs/sampler-seam1.console`, `samples/seam1.jsonl` (512
samples), `make_prod_config_seam.py`. The seam boot's server log is
`logs/prod-swift15-f16kv-dflash-w4-q4_0-mixed-20261129-232152-1463240.log` and the engine log is
`logs/engine-prod-champion-20261129.log` (shared, both tuples).
