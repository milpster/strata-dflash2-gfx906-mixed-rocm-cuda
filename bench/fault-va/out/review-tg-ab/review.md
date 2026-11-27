# Review: tg_ab.sh launch safety, window-12 evidence, returned docs

Reviewer lane: read-only, CPU-only. No boot, no engine invocation, no GPU query, no signal,
no build, nothing touching :8009/:8019. One review note plus focused CPU checks under
`bench/fault-va/out/review-tg-ab/`.

Subjects
- `bench/fault-va/tg_ab.sh` @ `cfb5c41712` (sha256 `49c1c33e…`, re-hashed by me)
- `bench/fault-va/diag_boot.sh` @ `d80383300c`
- `bench/fault-va/test_tg_ab.sh` @ `73637e2fac` + suite log `out/test-tg-ab-suite.log`
- docs: `dce1c2a279`, `fd2fdae2ca`, `c40e014f34`, `42a6567bd9`
- window 12: `validation/20261127-163000.{json,md}`, per-stamp engine logs, `window12-analysis.md`, `window12-validation.log`

## Verdict

| subject | verdict |
|---|---|
| `tg_ab.sh` as committed | **BLOCK** — two independent hard blockers, one medium, several low |
| window 12 numbers as recorded | **ACCEPT** — every quoted figure re-derived from the artefacts below |
| returned journal/report corrections | **ACCEPT with 2 wording repairs** (not blocking a GPU lane; they are document defects) |
| "fix cost < 1 %" / eradication / speedup | already withdrawn in the settled text; nothing here reinstates it |
| promotion | not claimed anywhere I read; none is justified by this evidence |

A full A/B must not run on `49c1c33e…`. The next step is the owner's bounded repair, then a NEW
review of the new hash, then one fixed-engine boot/one read real rehearsal (>=128 generated),
then the matrix. No approval of the old hash carries over.

## BLOCKER 1 — the arms are not the same tuple; the direct arm cannot boot

`tg_ab.sh:219` maps staged -> `--arm A`, direct -> `--arm B`; `boot_command()` (`:216`) passes that
to `diag_boot.sh`, which forwards it to `port_ab_configs.derive()` (`diag_boot.sh:1390`, `:1407`).
`--arm` is **not** a measurement label: it selects `port_ab_configs.py:38 ARMS` — base config,
server tree, helper binary, spill flag and pool env.

Proof (my CPU run, `derive-diff.log`, exit 0):

```
A exe    run/fsclamp-bin/rpcw-hip/strata        B exe    run/port0218-nohuge-bin/rpcw-hip/strata
A cwd    v0215                                  B cwd    run/port0218-server
A helper fsclamp-bin/.../strata-expert-helper-patient 9d16742d
B helper port0218-nohuge-bin/.../strata-expert-helper 58c3ae02
B only   env STRATA_POOL_NOHUGEPAGE=1; args --conversation-spill-mib 0
```

So staged and direct differ in engine **and** server code (which emits the judge line), helper
binary, helper argv target, pool THP env and argv. `settings_sha256` is equal only because
`blank_declared()` deliberately blanks those two "declared structural pairs"; in this A/B they are
not inert.

Worse: the direct boot cannot start. `flag-check.log` (exit 0) shows `--conversation-spill-mib`
absent from **both** pinned binaries, and absent from both source trees; an unknown flag exits 2
(`Strata-wt-prefix/src/program/generate.cpp:4331`). Boot 2 therefore fails at engine start and
`tg_ab.sh:429-434` aborts with exit 1 after one staged boot, 0 pairs.

Both engines are the same lineage (`1bf637d4bc`; staged adds `2c0491368c` + `5f0ddfcd30`), so the
comparison is expressible with ONE tuple.

Minimum repair (owner ses_de2661e1):
1. Use one config arm for both boots (both engines accept arm A's 40 flags — `flag-check.log` says
   missing 0) and stop emitting `--arm A/B` as a measurement concept; keep only the report labels.
2. Add a preflight (dry **and** run) that patches both engines' configs and refuses unless they are
   equal after blanking only `exe` and `trial_note`: same `cwd`, `args`, `env`, `helper`,
   `helper_sha256`, `helper_argv`, `settings_sha256`. Print the diff it checked.
3. Update `test_tg_ab.sh` accordingly: its current assertions *require* `--arm A` and `--arm B`
   (`:101-102`, `:151`) and pin the old SHA (`:22`); both must move to the new settled subject,
   not be weakened.

## BLOCKER 2 — the workload EOSes at 8–12 tokens; the run would measure nothing

Same corpus the script uses (`alt58k-seed1730/1731/1732`, 323,200 B) and the same parity body
(`ab9_driver.py:73-96`: temperature 0, `enable_thinking:false`). The archived judge lines show
**8 or 12 generated under a 16-token cap**, i.e. the model chose EOS before the cap:

```
... 58460 tokens ... 8 generated in 487 ms (16.4 tok/s)
... 58334 tokens ... 12 generated in 772 ms (15.5 tok/s)
```

(`logs/ptrguard-W8-A-pp-r0-20261127-170504.engine.log`; records `max_tokens: 16`.) A 256 cap
cannot lengthen an EOS decision. Every read would be < `MIN_GEN=64` (`tg_ab.sh:56,391-392`), so
`pairs.n=0` and the run exits 1 after 4 full boots — the fail-safe works, but no number is
produced. The stub only "proves" 256 because it hardcodes `GENS=(256 256)` / `37`.

Minimum repair:
1. Before the matrix, prove on record that the exact corpus+body reaches >=128 generated, or
   change the prompt/request body so it decodes long (and record the change).
2. Add the gate as code: a single-boot, single-read rehearsal mode (or a `--require-gen` precheck)
   that aborts before the matrix if the read is below `2*MIN_GEN`.
3. Add `MIN_GEN <= MAXTOK` validation (`:119-120` currently allow `--max-tokens 32 --min-generated 64`).

## Medium / low findings (fix in the same pass)

| # | path:line | finding | minimum repair |
|---|---|---|---|
| M1 | `tg_ab.sh:308,381-384` | The judge regex captures `reused` (group 2) but the parse never asserts it is 0, so a warm read is accepted and priced as "cold". | Capture group 2; reject `reused != 0` with a named reason; add to the report row. |
| M2 | `tg_ab.sh:612-616` | Any `PAIRS > 0` returns 0 and prints `ok`, even with requested pairs not formed (the persisted suite records exactly this: 3/4 pairs, rc0, RED). | Require `PAIRS == TOTAL_BOOTS*READS` for success; otherwise print INCOMPLETE and exit non-zero. Keep the report and rejected reasons. |
| M3 | `tg_ab.sh` (no trap) | If the script is interrupted, it does not forward TERM to the running `diag_boot.sh`; the test harness does not prove teardown under signal either. | Add `trap` on EXIT/INT/TERM that TERMs the current child pid, waits, then verifies port free; no new pkill. |
| M4 | `tg_ab.sh:240-262` (dry) + boot loop | The dry run only prints commands; it never derives the configs, so it cannot catch Blocker 1. No per-boot re-check of port/engine. | Run the equality preflight in dry mode; re-check port and serving pids before each boot. |
| L1 | `tg_ab.sh:428` | Only `PIPESTATUS[0]` is checked; a failed `tee` (full disk) loses the console yet the boot is recorded as clean. | Check `PIPESTATUS[1]` too; fail the boot if either is non-zero. |
| L2 | `tg_ab.sh:287,504` | "clocks: operator-fixed" is printed/recorded as if verified. No window records sclk/mclk. | Say "operator intent; not measured" in both JSON and MD. |
| L3 | `tg_ab.sh` output paths | The stamp is second-granular and an existing report/boot dir is not refused. | Refuse if `$MD` or `$OUT/boots/$STAMP-*` exists. |
| L4 | `tg_ab.sh:308` | The prompt size is not checked against the expected ~58.4k/323,200 B, so a truncated corpus would still be priced. | Record and assert `prompt_tokens` within a stated band. |

Not a defect: per-boot `FAULT_VA_DIAG_ROOT` (`tg_ab.sh:216`) means the engine log, records and sockets
are per boot (verified: `leg_paths(out=DIAG)`), so the shared-elog trap that affects window 12's
records does **not** apply to this harness. `MIN_GEN` rejection, fail-fast rc, memory-beside-rate
and sha provenance all behave as claimed in the stub fixture.

## Evidence I re-derived (my commands, exits, logs)

| check | command | exit | result |
|---|---|---|---|
| subject identity | `sha256sum tg_ab.sh` vs `git show cfb5c41712:...` | 0 | both `49c1c33e457a…` |
| syntax / lint | `bash -n`; `shellcheck -x` | 0 / 0 | clean |
| arm config diff | `python3 out/review-tg-ab/derive_diff.py` -> `derive-diff.log` | 0 | cwd/helper/env/args differ; `cross_arm_diffs {}` only because the two pairs are blanked |
| flag acceptance | `python3 out/review-tg-ab/flag_check.py` -> `flag-check.log` | 0 | arm A: 0 missing both engines; arm B: `--conversation-spill-mib` missing both |
| EOS on real corpus | per-stamp engine logs + records `max_tokens 16` | 0 | 8/12 generated = EOS, not the cap |
| W12 counts | `validation/20261127-163000.json` + per-stamp logs | 0 | 4 boots x 3 reads, 0/12 faults, per-boot 243.5/269.0/286.4/255.2, mean 263.525; min avail 8237, max swap 5714, max RSS 37396 |
| control bases | clean-boot means + per-stamp reads | 0 | 204.96 = mean(204.87, 204.43, 205.57); 208.07 = mean of 10 good per-read values |
| shared-elog trap | slicing `record.elog` by its own offsets | 0 | returns the LAST boot's 295.2/250.4/219.9 for three stamps — the analysis note is right; my 208.07 used per-stamp files |
| doc digests | `sha256sum window12-analysis.md window12-validation.log` | 0 | `1b862ea5…` / `5dd76468…`, matching the journal labels (both labelled SHA-256) |
| test suite | `out/test-tg-ab-suite.log` | 1 | 54 pass, 0 fail, 1 acceptance gap (= M2); test pins the old SHA |

## Document reconciliation (non-blocking repairs)

ACCEPTED as accurate: W12's 0/12 is presented as one regime, no pooling, no probability, no clocks,
no speedup, no-cost/speed claim, idle-vs-in-leg comparison refused, `ENGINE-PIN` negative-swap line
flagged, control 212.7 flagged as fault-truncated with 204.96/208.07 shown, `<1 %` /
"bounded by construction" withdrawn with a dated trail, unresolved crash families kept open, no
promotion. The two digest labels are correct (SHA-256, full 64 hex).

Two repairs for the journal owner (ses_de7a953c):

1. `journal/fault-cause-2026-11-26.md:671` and `:716-717` still carry the W9 "0.87^12 = 19 %" and the
   W10 "24 reads … 3.5 % … 30 reads … 1.5 %" arithmetic, while the new W12 section
   (`:793-848`, esp. `:842`) says "no pooled fault denominator, probability or rate spanning windows" and the
   report (`optimisation-report:559-563`) withdraws the same arithmetic. Add a dated correction in
   the W9/W10 sections (keep the old text): those figures assume independent reads and the 24-read
   figure pools two windows; both are withdrawn, and the two 0/12 observations stay separate.
2. `journal/fault-cause-2026-11-26.md` W12 "No ring fault, corruption or overflow artefact exists
   anywhere in this window" is stronger than the C2 evidence (a word-boundary grep of logs). Reword
   to "no matching line was found; with the guard off, ring notices were not testable", which the
   following sentence already says.

Optional: `window12-analysis.md` per-position "+25.0 / +30.5 / +32.1 %" should be labelled
descriptive-only in the table itself; the verdict already refuses a speed claim, but those
percentages are easy to lift out of context.

## Dependency note: long-decode-copy-risk.md (static, non-differentiating — but its "safe as-is" case does not apply here)

The note is at `/mnt/srcds/Strata-wt-helper-ipc/bench/fault-va/out/long-decode-copy-risk.md` (worktree-local,
not in the main checkout). Its central separation is confirmed by me:

- `expert_source.cpp` and `generate.cpp` are byte-identical between `1bf637d4bc` and `5f0ddfcd30` (diff -q exit 0),
  and `ExpertCache::fill_slot` is in `expert_cache.cpp` only, so the **hit-admit direct H2D route is the same in
  both arms**: it cannot explain a staged-vs-direct delta. The ring commits touch `expert_cache.{hpp,cpp}`
  (plus CMakeLists, a test and a journal), not that route.
- The wiring gate is real: `generate.cpp:10463-10464`.

Three corrections the next review must carry:

1. **The note's "default config: safe as-is" does not describe this harness.** The diagnostic/A-B config carries
   `--expert-cache auto` and `STRATA_RAM_BUDGET_MIB=36864` (checked in
   `bench/fault-va/out/diag/configs/W8-A-pp-r0.json`; derive writes the budget into every arm). So in these boots
   the hit-admit source **is** a `PoolLease` in **both** arms — the note's own "unverified here" caveat is the
   live case. Still non-differentiating, but a guarded one-leg check (`STRATA_PTR_GUARD=1`, grep
   `where=expert_source:hit_fill.blob` for `in_pool=1`) is warranted before a long window, not optional.
2. **"Extra tokens add lookups, not fills" is an assumption, not a result.** Admission continues while free
   slots remain; later tokens route different experts. Only a full cache turns later misses into refusals. The
   note marks itself UNCONFIRMED STATIC ANALYSIS; keep that label and do not let 256 be called inert.
3. **Its runtime acceptance command does not work.** It proposes `grep -a '^DONE ' <elog>`; no `DONE ` line
   exists in any preserved engine log (checked `ptrguard-…-170504.engine.log`, child and helper logs, count 0 —
   the server consumes the DONE pipe and emits `strata serve: prompt ... N generated ...`). The available
   observable is the judge line's generated field (which `tg_ab.sh` already parses) plus `0 reused`; the DONE
   line needs a new log tap. Cite `generate.cpp:23808` (not :23803).

Requirement for the opt-in corpus mode (next source review): one file **per seed** (the read loop's
`alt58k-seed$seed` shape), deterministic and sha-pinned, identical bytes for the same seed across arms; a single
`--corpus` path reused for `--reads > 1` must be refused, because the second read would be the same prompt and
could reuse KV. Actual generated >=128 **and** `0 reused` remain runtime proof from the judge line; the cap is
not proof. Then the single 1-boot/1-read canary, then the matrix.

## What must not be claimed from this evidence

- "The fix costs < 1 %" or any bound: only a memcpy estimate at an assumed 10 GB/s exists.
- "The fault is eradicated": 30 reads is the project's bar, not proof; 0/12 x 3 windows are separate.
- "Staged is faster": W12 vs the historical control differs in build, day, box state and unrecorded
  clocks; reads within a boot are correlated.
- "The A/B was reviewed and is ready": only `49c1c33e…` was reviewed, and it is blocked.
