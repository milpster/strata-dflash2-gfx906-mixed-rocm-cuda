# Champion configuration

## PROMOTED 2026-12-09 ~19:37Z (operator pre-decision 2026-12-09, "already mark lent1 for
promotion to champion/prod"; executed on the PASS verification battery): the anchorfix-k1
engine serves prod

Engine **76fdc2f4f5bac498f70569183e27189fc788033dc8fa0d07e4fdd3d67f8346ba**
(`run/candidate-pin-20261209-anchorfix-k1/rpcw-hip/strata`; source: the helper-ipc-diet
worktree @ **f237b1573d**, built `build-906-k1` with the canonical gfx906 configure +
`-DSTRATA_COLD_FILL_LEND_K=1` — **one binary carrying both** the anchor-mount fix
(`dd59c56630` the best() lookup over ckpt_prefixes + both fill sites, `d36df99886` the
restore-side consumer, `5fe335ff68` the gated trace) and the k=1 cold-fill lend flip) +
helper **9d16742d5f30e9c1…** (byte-identical copy; both shas in the pin's PIN-SHAS.txt) +
config `prod-config-20261208-park-gain-60000-ram-2048-armed.json` (THREE diffs vs the
2026-12-01 champion config: park-gain 4096→60000, conversation-ram-mib 512→2048, exe → the
pin engine; its env block carries STRATA_GEN_ANCHOR=1 + STRATA_GEN_ANCHOR_MIN_TOKENS=16384).
The window booted through the sha-guarded clone
`launch-prod-anchorfix-k1-parkgain60k-ram2048-armed-20261209.sh`; at promotion the standing
launcher's BIN/CONFIG defaults were repointed to this pin + config, so a bare boot lands on
this tuple.

**Verified.** Boot identity exact (engine /proc exe sha 76fdc2f4, the park-gain 60000 +
ram-mib 2048 cmdline, the machine-facts ldd, the RAM-ceiling 2048 echo, the gen-anchor echo,
the k=1 cold-fill arithmetic cap 14.86 == filled 14.86 GiB — impossible under the k=2
reserve; the "2 x lent 29.78" boot-line label is stale text from the k commit, the arithmetic
is the proof); real completions round-trip; the verification battery **5a-5f PASS**
(`bench/fault-va/out/apply-window-20261209-battery/`: the 60k write gate live, every
continuation mounts at a deep published pair — never the 16384 lattice floor — the switch
case mounts at its own newest anchor 206315-of-206447, anchor-less restores keep the old
rule, the all-or-nothing RAM ceiling holds, the RAM park proven `parked=1`); the fix's own
oracle review **APPROVED** (the p≥n residual closed: the anchor mounts in both prompt
shapes; no regression). k=1 speed carries on the frozen oracle-approved record (+2.5%
prefill, +9/+11.4% TG, byte-identical temp-0 replies) — NOT re-measured this window per the
plan.

**Honest open items.** The from-RAM restore wall was not exercised this window (no
RAM-parked conversation was evicted from the live KV pool; the old champion's 198.5 ms at
6646 tokens stands on record); the 24.6k-token leg parked disk-only vs the plan's ≤~80k
RAM expectation (a bytes-field discrepancy, ~124 vs ~15 KiB/token, flagged to the
partial_ram_restore lane — the next work, parked plan
`bench/fault-va/out/partial_ram_restore_for_conversation_cache-plan-20261208.md`).

**Rollback** (one boot to the 2026-12-01 upstream-ports champion; ABSOLUTE paths required):

```sh
cd /mnt/srcds/Strata && ./stop-prod.sh
STRATA_PROD_BIN=/mnt/srcds/Strata/run/candidate-pin-20261201-upstream-ports \
STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-champion-20261201-ports.json \
STRATA_PROD_HELPER_FILL_MIB=7500 setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh >> logs/rollback-boot.log 2>&1 &
```


## SUPERSESSION NOTE (2026-12-05, WS0 verification)

The 2026-12-02 stage-3 PIPE promotion (`prod-config-champion-20261202-pipe.json`, exactly one env
addition: `STRATA_PREFILL_HELPER_PIPE=1`) was **reverted by the 2026-12-03 operator order**. The
launcher defaults (lines 36-39), `CHAMPION.json` and live prod all serve the **2026-12-01
upstream-ports tuple** below. Verified live 2026-12-05: engine `6e2b48f4` + helper `9d16742d`
from `/proc` on :8009, health 200, and no `STRATA_PREFILL_HELPER_PIPE` in the engine environ.
The pipe config is superseded and kept only as the one-boot forward path.

Everything new starts here. A window, a trial, a baseline or a fix is derived from this
configuration; nothing starts from an older build, an older pack or an older launcher.
If a lane needs a different setting, it changes one thing on top of this and says so.

Last updated 2026-12-01. Supersedes every earlier "winner", "champion" or launcher default.

## PROMOTED 2026-12-09 ~22:27 (orchestrator, under the operator's "finish on your own" mandate and the oracle's promotion ruling): the re-read fix engine serves prod

Engine `run/candidate-pin-20261209-convfix-k1/rpcw-hip/strata` = **`5248d7cf8b61a058`** (sha256 `5248d7cf8b61a05804ff03a16da829eae8e2af6853f4289affd6c2a70a00cb06`), expert helper **`9d16742d5f30e9c1`** (unchanged from the anchorfix pin), config `prod-config-20261209-convfix-k1.json` (sha256 `87d9d79bbe7fec01...`; the armed park-gain-60000 / ram-2048 config with **only** `exe` changed), conversation cache dir `run/prod-staged-fix-cache`.

What it fixes: when a parked conversation was mounted from the disk cache, the engine re-read the whole prompt instead of reusing the mounted prefix. The fix makes a regenerate reuse the checkpoint.

Window evidence (`out/window-promo-20261209-convfix-k1`, one run, window arm on 5248d7cf with defaults, no adapt flag):

| Leg | Prompt | Reused | Fresh | Wall | Limit |
|---|---|---|---|---|---|
| A0 fresh | 75,961 | 0 | 75,961 | 163.8 s | <= 171.4 |
| R2-1 | 75,961 | 75,954 | 7 | 8.0 s | <= 12.7 |
| R2-2 | 75,961 | 75,954 | 7 | 4.6 s | <= 12.7 |
| R2b edited | 76,070 | 0 | 76,070 | 160.4 s, HTTP 200, no stall | <= 200 |

Temperature-0 parity was **false** in that window (two answer shas, 35-token delta). That is the documented adaptive-tier non-determinism, not a regression of this fix: `include/strata/core/adapt_async_default.hpp:11` and `generate.cpp:16748-16750` say a swapped-in expert can be computed on the GPU or the CPU depending on when its copy lands, and `generate.cpp:20814-20816` guarantees token-for-token equality only with `--adapt-swaps 0`. That pinned boot passed separately: A0 and both reuse legs returned answer sha `9d3addbb...`, 558 chars, 217 tokens. Reuse itself worked in both window runs. Because the runbook's STEP 5 is skipped whenever parity fails, no champion arm or cross-build comparison was produced; the oracle ruled it unattainable by design on this engine under default flags.

Live proof on the promoted prod: one 39,822-token prompt sent twice. First call 0 reused + 39,822 read in 104,555 ms; second call **39,817 reused + 5 read in 215 ms**; no `reading the prompt again` line follows the second request.

Launcher defaults repointed so a bare invocation tracks this promotion: `launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh` line 42 BIN and line 47 CONFIG, commit `0903a66556`. Rollback: `STRATA_PROD_BIN=run/candidate-pin-20261209-anchorfix-k1` and `STRATA_PROD_CONFIG=prod-config-20261208-park-gain-60000-ram-2048-armed.json`, same stop and boot sequence.

## PROMOTED 2026-12-01 ~18:04 (operator order, "Promote now"): the upstream-ports engine serves prod

Engine **6e2b48f45d26fa2095c61909dd7d6f574d058fe7cab9b3a9a7a5f951a9bca70c**
(`run/candidate-pin-20261201-upstream-ports/rpcw-hip/strata`; source: the poolfix champion
**7f68dd9db7** + 7 upstream serve/setup ports, branch `fixer/upstream-ports-20261130` @
**dcc35064f4** — the P0 seam server.py `f16b07b3cd`, socket timeouts `9d86385127` (99b1),
`65979ff786` (89ef), the blk-3370 finally union `547469c031` (cb275), ANSWER_RESERVE_MIN
`7d2b228192` (33cf), setup.py `d4d2d2f301` (3b835); `041d636a64` (6520) verified-equivalent,
NOT applied. **src/ is byte-identical to the poolfix champion's** — G3's run-mode logprob TSVs
are byte-identical, sha d6d875bc both arms) + helper `9d16742d5f30e9c1…` (unchanged, symlinked)
+ config `prod-config-champion-20261201-ports.json` (`e984da2a…` = the poolfix prod config with
exe, trial_note and the reasoning settings changed). Boot via
`launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh` — the BARE invocation is the primary form
(the launcher defaults point here since the 2026-12-03 operator order); an explicit env form needs
ABSOLUTE paths (the server runs from `run/port0218-server`): `STRATA_PROD_BIN=/mnt/srcds/Strata/run/candidate-pin-20261201-upstream-ports`,
`STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-champion-20261201-ports.json`,
`STRATA_PROD_HELPER_FILL_MIB=7500`.

**What this promotes.** The server/terminal layer joins upstream: 7 robustness/behavior ports on
the serve path — the engine binary is unchanged. Full gate ladder G0-G7 PASS (build clean,
456/456 serve units, 0 port-caused test failures, logprob TSVs byte-identical, the sanity row in
the champion band, cold-fill within 1.4%, 69+ min sustained load with ZERO faults, memory +0.04%).
~13.1 h continuous serving before promotion, 0 XDMA-class faults (the sampler watchdog armed
throughout).

**The reasoning settings (operator order 17:38).** `reasoning_budget_tokens` 2000 → **60000**
(of 65536; the old cap cut thinking at ~3%, hit twice in the G6 lane) and the effort at the
maximum: **`"high"` in the config** — the config-path validator (serve/server.py:9448) accepts
only none/low/medium/high, and `"high"` maps to the template's **xhigh** sentence
(serve/frontend.py:135). LESSON (cost one crash-looped boot): `"xhigh"` as a config spelling is
rejected — the supervisor respawns forever on it; `"high"` IS xhigh on this family.

**The 17:06 incident** (`bench/fault-va/out/upstream-ports-window-20261201/engine-sigbus-gpu-reset-20261201-1706.md`):
gen 1 (13.1 h) died SIGBUS (exit -7) on a GPU fence-fallback + reset on card 09:00.0 (Radeon VII)
mid-lane-turn — NOT the fixed XDMA class (0 page faults; the sampler's capture-170701 = a gen jump
with no fault address; no OOM-kill). The supervisor respawned gen 2 in 5 s, same binary; the
subagent lane survived its mid-turn death. First occurrence of the class on this tuple; watched,
no action.

**The R5 window (17:46-18:11).** The det-twin on the champion: `d8da0c01…` on both sides (the
byte-identity item closed). The promoted boot: health 72 s, gen 1, `/proc` sha exact, the probe
`promoted ok` (HTTP 200, 2.36 s). Row2 (the fresh-boot repeat): cold 285.349 s (+0.46% over the
n=9 band top — a boot-state confound, 12 GiB swap in flight), warm 24.09 s inside. Record:
`bench/fault-va/out/upstream-ports-promotion-2026-12-01.md`.

**Rollback** (one boot to the poolfix pin; **never roll to a pre-poolfix engine — the XDMA fault
returns**):

```sh
cd /mnt/srcds/Strata
STRATA_PROD_BIN=/mnt/srcds/Strata/run/champion-pin-20261130-poolfix STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-champion-20261130-poolfix.json STRATA_PROD_HELPER_FILL_MIB=7500 setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh >> logs/rollback-boot.log 2>&1 &
```

**ABSOLUTE PATHS REQUIRED** (found live 2026-12-05, WS0 step 2 of the adoption plan): the mixed
launcher's server runs from `run/port0218-server`, not the repo root, so a RELATIVE
`STRATA_PROD_CONFIG` fails with `FileNotFoundError` and the pair respawns forever — the relative
form recorded here before this note was BROKEN AS WRITTEN. **Rollback TESTED LIVE 2026-12-05
08:42-08:43:** the poolfix tuple booted one-boot via the command above — health 200 after ~60 s,
engine `b118f63c450853f2` + helper `9d16742d5f30e9c1` verified from `/proc`, one real completion
completed — `done: 4 tokens`, `finish_reason=length`; it reached max_tokens while still thinking,
so it has no answer text (oracle-verified against the 08:42 log, 2026-12-05) — then stopped and the
champion restored and re-verified (`6e2b48f4` + `9d16742d`, health 200, no pipe env).

**Standing watchdog:** the passive sampler stays armed (pid 333724); it re-attaches to each
generation by itself. Leave it running.

**Open follow-ups:** R5b the live server.py deploy (the UNION build — every deployment act
operator-signed); the G2 failure investigation parked mid-run on the operator's 17:45 order (the
session retained, classes 2-3 done); the ADOPT-3 lanes (#6471 > #6107 > #7546-A, the
execution-ready briefs); the prod performance-profile investigation.

## PROMOTED 2026-11-30 ~22:00 (operator order, "Promote now"): the poolfix engine serves prod

Engine **b118f63c450853f29ab4ec32b2011bfecafab573285e498c36ef3e9b1a0d988e**
(`run/champion-pin-20261130-poolfix/rpcw-hip/strata`; source: the seam carrier **afb8a50553**
(champion source `0c6b2dde97` + the answer_room seam's three hunks) **plus** the XDMA-fault fix,
branch `fixer/pool-zap-vs-copy-20261130` @ **7f68dd9db7**: an always-on `ptr_guard_in_pool()` test at
the three copy boundaries — `a_in_one` in `src/program/generate.cpp` and the two batched
`copy_blobs` sites — so a pointer inside the managed pool is staged through the pinned queued ring
and never handed to the copy engine; non-pool sources take the unchanged raw `cudaMemcpyAsync`
(pool-only staging, the oracle-reviewed narrowing)) + helper `9d16742d5f30e9c1…` (unchanged,
symlinked) + config `prod-config-champion-20261130-poolfix.json` (= the seam config with **only the
`exe` path and `trial_note` changed**). Boot via
`launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh` with
`STRATA_PROD_BIN=/mnt/srcds/Strata/run/champion-pin-20261130-poolfix`,
`STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-champion-20261130-poolfix.json`,
`STRATA_PROD_HELPER_FILL_MIB=7500` (all ABSOLUTE — see the rollback note above; relative paths fail).

**The fault this closes.** The XDMA read-after-unmap fault took the previous champion down 8 times
(02:10 through 19:13 on 2026-11-30). Fault #8, captured live by the passive sampler at 19:13:08
(VA `0x7f524e9fb000`), sits **inside** the 32 GiB pool VMA `0x7f4ddc800000-0x7f55dc800000` — STABLE
across all 240 pre-fault snapshots, `Rss == Locked == AnonHugePages == 33554432 kB`, `Swap 0`. So the
page existed and was resident; the GPU's view of it was invalidated. **No zap site exists in the
engine** (the pool subtree holds zero `madvise`/`munmap`/registration calls) and THP/NUMA/disk are all
excluded by measurement. The cause is a **copy**: the pool is an anonymous `mmap` the engine never
registers, so a copy queued straight from it rides the runtime's transient userptr mapping; a second
queued transfer still holding a translation into that range faults mmhub0 PERMISSION at a host VA the
CPU still holds resident and locked. Full arc: `bench/fault-va/out/seam-gpu-fault-diagnosis-2026-11-30.md`
§§1-10.

Identity, from the boot's own lines: `read_window=8`, `pool_bytes=34359738368`, helper fill 7500 MiB
→ the same 3,934 slots / 7.32 GiB / 41 MiB free of 7,842 preflight line as the 2026-11-29 and seam
boots; health ok, context 262,144. Env triple verified from `/proc/204611/environ`:
`STRATA_REFILL_STAGE_ALL=1`, `STRATA_STAGE_TRIM=1`, `STRATA_COLD_FILL=3`,
`STRATA_POOL_READ_WINDOW=8`, `STRATA_RAM_BUDGET_MIB=36864`, `STRATA_SESSION_RESTORE_PINNED=1`.

**Window evidence (2026-11-30 20:29 → 22:00, ~95 min, ~67+ min of sustained growing-context agent
load).** One completion probe at boot returned `window ok` (HTTP 200, 2.09 s wall; prompt 61 tokens /
45.8 tok/s, predicted 40 tokens / 29.2 tok/s, draft 20 accepted 15). Then **ZERO faults**: 0 kernel
faults after the 20:29 start, the elog's abort total unchanged at 8 (all pre-window), and the
sampler's six new captures (20:24-20:29) are generation-jump dups from the failed first boot, carrying
no fault address. The old binary faulted every 10-50 min under this same profile (1-6 expected in the
window). **No decode regression:** 49 turns averaged **29.7 tok/s** vs the pre-fix comparable **26.6
tok/s** (the 19:13 generation-10 log, same agent profile); expert cache 95.0 % hit; memory flat
(50 / 62 GiB used, 0 swap).

**Build-config lesson (cost one failed boot).** The first pin, `da0749c7…` (built 20:08), was
**UNBOOTABLE**: its configure omitted `-DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF`, the box's
DFlash runtime flags per the machine facts, so the engine aborted with `dflash2: rebuild with
-DSTRATA_ENABLE_DFLASH2=ON` in a supervisor crash loop. The rebuild at 20:27 from the same branch HEAD
`7f68dd9db7` added them and is the promoted sha above. Always configure with the box's DFlash2 set.

**Rollback** (one boot to the seam pin, no re-pin of any file):

```sh
cd /mnt/srcds/Strata
STRATA_PROD_BIN=run/champion-pin-20261130-seam \
STRATA_PROD_CONFIG=prod-config-champion-20261130-seam.json \
setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh >> logs/rollback-boot.log 2>&1 &
```

Deep rollback: `run/champion-pin-20261129` + `prod-config-champion-20261129.json`. All pairs are
untouched. Records: `bench/fault-va/out/poolfix-promotion-2026-11-30.md` (this promotion),
`bench/fault-va/out/seam-gpu-fault-diagnosis-2026-11-30.md` §§1-10 (the arc), `seam-promotion-2026-11-30.md`
(the previous promotion, kept below as history).

**Standing watchdog:** the passive sampler stays armed (pid 333724) against
`logs/engine-prod-champion-20261129.log` and the supervisor state; it re-attaches to each generation
by itself. Leave it running.

**Open follow-ups:** (1) the read-window width (`STRATA_POOL_READ_WINDOW`) has never been swept on the
fixed path — 8 is carried from the 2026-11-29 promotion, not re-measured with the fix in; (2) two plan
one-liners remain outstanding in the upstream update plan.


## PROMOTED 2026-11-30 ~01:47 (operator order, "Promote champion+seam now"): the seam-only engine serves prod

Engine **36c450bc24facdb09c814513ee27607f5c9e5060142b77f72129fd2737e1d22b**
(`run/champion-pin-20261130-seam/rpcw-hip/strata`; source: the 2026-11-29 champion's exact tree,
`0c6b2dde97` in the `helper-ipc-diet` worktree, plus the answer_room seam's three hunks in
`src/program/generate.cpp` — 25 insertions / 2 deletions, ONE file: `STOP keep`, the live_ok-gated
continuation print, READY advertises `keep`; branch `fixer/seam-only-20261130` `afb8a50553`) +
helper `9d16742d5f30e9c1…` (unchanged, symlinked) + config
`prod-config-champion-20261130-seam.json` (`82fcee75…` = `prod-config-champion-20261129.json`
`7dcb08f7…` with **one line changed**, the `exe` path). Boot via
`launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh` with
`STRATA_PROD_BIN=run/champion-pin-20261130-seam`,
`STRATA_PROD_CONFIG=prod-config-champion-20261130-seam.json`,
`STRATA_PROD_HELPER_FILL_MIB=7500`.

**This is NOT main+seam.** `run/champion-pin-20261129-seam` (`4eac3718`, main at `bc168f6c31`) was
rejected on 2026-11-29: it faulted the sanity row with `#879` (1 fault in 3 cold reads). The
isolation leg (2026-11-30) proved the fault rides in main's 1030-commit delta, not the seam: the
same three hunks on the champion's own source ran **8/8 cold 144k rows clean, 565.7–575.2 tok/s**.

Identity, from the boot's own lines: `read_window=8`, `pool_bytes=34359738368`, resident_pairs=0
at boot (the cold fill runs inside the first request on this engine); helper fill 7500 MiB →
**3,934 slots / 7.32 GiB, 41 MiB free of 7,842** (identical preflight line to the 2026-11-29 boot);
health ok, context 262,144; one completion probe returned `ready` (57 prompt / 28 gen).
Sanity row (dec144k, thinking off, round-3 template): **cold 143,865 read in 251,775 ms = 571.4
tok/s, 718 generated, wall 275.1 s; warm 21.8 s, 757 generated; 0 `#879`** — inside both the
2026-11-29 champion band (566.7 tok/s / 253.85 s) and the isolation band (565.7–575.2). Memory:
peak RSS 37,056 MiB, min_avail 12,752 MiB, max_swap 4,445 MiB, VRAM card2 16,355 / card3 16,240 MiB
— the same envelope as the 2026-11-29 champion's rows.

Cold-row note: the first row after the boot (`promo1`) came back **warm** (143,858 reused + 7)
because the conversation cache still held the dec144k session from earlier windows. The cache dir
was moved aside (`run/prod-staged-fix-cache.prepromo-20261130-014623`, a new empty dir in place),
prod re-booted, and the judged row (`promo2`) read all 143,865 tokens from zero.

**Rollback** (one boot, the env triple matters — the launcher defaults are the 2026-11-25 tuple):

```sh
./stop-all.sh
STRATA_PROD_TREE=/mnt/srcds/Strata STRATA_PROD_WORK=/mnt/srcds/Strata/run/port0218-server \
STRATA_PROD_BIN=/mnt/srcds/Strata/run/champion-pin-20261129 \
STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-champion-20261129.json \
STRATA_PROD_HELPER_FILL_MIB=7500 bash launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh
```

Deep rollback: `run/champion-pin-20261128` + `prod-config-champion-20261128.json`. Both pairs are
untouched. Record: `bench/fault-va/out/seam-promotion-2026-11-30.md`.

**Honest caveat:** the sanity row is thinking-off. The seam's wrap path (`STOP keep` → continuation
from the generated tail) is validated only on the forced-budget answer_room leg; the natural 144k
wrap event remains unreproduced, so the promotion rests on the seam's inertness under a normal
completion plus the isolation leg's 8 clean rows.


## PROMOTED 2026-11-29 ~15:28 (operator order): the R3 cold-fill tuple serves prod

Engine **6bb8a5067b8d2ae5e5086ee6a33e44c82c7fb45b68bacd4d25a8beb3a6bf5fbf**
(`run/champion-pin-20261129/rpcw-hip/strata`, source `0d0fa01a3f` in the `helper-ipc-diet` worktree:
the sized cold-fill cap, the evictable pins, the pool dump at every refill refusal) + helper
`9d16742d5f30e9c1…` (unchanged, re-pinned) + config `prod-config-champion-20261129.json`
(`7dcb08f7…`, the 2026-11-28 config plus **four env keys**: `STRATA_COLD_FILL=3`,
`STRATA_POOL_READ_WINDOW=8`, and the two measurement-only keys `STRATA_PREFILL_TIMING=1`,
`STRATA_DECODE_TIMING=1` that the verified arms ran with). Boot via
`launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh` with `STRATA_PROD_BIN=run/champion-pin-20261129`,
`STRATA_PROD_CONFIG=prod-config-champion-20261129.json`, `STRATA_PROD_HELPER_FILL_MIB=7500`.

Identity, from the boot's own lines: `read_window=8`; the cold fill
`cap 14.86 of 31.98 GiB usable (lent 14.89 + ring 1.90 + blob 0.00 reserved, slack 325 MiB, requested
0, floor 325); filled 7879 pairs = 14.86 GiB (0 refused, 1 skipped)` — **the same constitutive terms
as the verified R3c leg's line, differing only in the fill wall (10.5 s vs 11.2 s)**; helper 3,934
slots / 7.32 GiB, 41 MiB free of 7,842; health ok, context 262,144; one completion `2 + 2 = 4`
(stop, 32 tokens; body at `bench/fault-va/out/promotion-20261129/logs/completion-2plus2.txt`).
Sanity row (dec144k, thinking off, same template as round 3): **disk CUDA0 205.30 / CUDA1 198.46 GiB
(+1.38 % / +0.14 % vs R3c, -0.38 % / +5.95 % vs R2c — the window-8 duplicate-read signature)**, cold
143,865 read in 253,851 ms = 566.7 tok/s, wall 281.73 s (residual 0.099 s), warm 24.64 s at the top
of the clean 21.1–24.7 s band (gen-bound). The thinking cap did **not** produce a wrap-up
continuation on either row: one generation per request, `stop`, so the event cost is 0 s on this
prompt today. Memory: min_avail 9,267 / max_swap 4,414 MiB — co-tenants (vision server 974 MiB,
desktop) and carried-in swap, not the tuple: peak RSS is 37.1 GiB, unchanged. RAM margin adequate for
one request, **thin as policy: 4 GiB leaner than the venue, no stated floor**; VRAM binds (282 MiB
free). 0 faults of every class, 0 refusals.

**Rollback needs the env triple, not just the pin** (the launcher defaults are the 2026-11-25 tuple):

```sh
./stop-all.sh
STRATA_PROD_TREE=/mnt/srcds/Strata STRATA_PROD_WORK=/mnt/srcds/Strata/run/port0218-server \
STRATA_PROD_BIN=/mnt/srcds/Strata/run/champion-pin-20261128 \
STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-champion-20261128.json \
STRATA_PROD_HELPER_FILL_MIB=7500 bash launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh
```

`run/champion-pin-20261128` and `prod-config-champion-20261128.json` are untouched.
Record: `bench/fault-va/out/champion-promotion-2026-11-29.md`. The 2026-11-28 section below remains
the prior promotion record.

## PROMOTED 2026-11-28 ~18:52 (operator order): the batch-4 engine + trim + fault gates serve prod

Engine `87d267784ae66fb444bc6fe12efa782219fd27560e995d7989aa40ce84b576b4`
(`run/champion-pin-20261128/strata-engine`, a clean rebuild of approved commit `ef5c885ef0` — the fault
fix approved through 6 oracle rounds, the F1 layer-major group bound; two independent builds agree on
the sha) + helper `9d16742d5f30e9c1…` (unchanged), config `prod-config-champion-20261128.json`
(`6f9f20c9…`, the live staged-fix config + four env keys: `STRATA_STAGE_TRIM=1`,
`STRATA_REFILL_STAGE_ALL=1`, `STRATA_SESSION_RESTORE_PINNED=1`, `STRATA_GEN_ANCHOR=0`). Boot via
`launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh` with the `STRATA_PROD_BIN/CONFIG/WORK` overrides and
`HELPER_SLOTS=4600 RESERVE_MIB=0 FILL_MIB=7000` (helper filled 3,683 slots / 6.83 GiB).

**CURRENT OVERRIDE 2026-11-28 22:12 (operator order, not a new promotion): helper fill 7000 → 7500.**
"reduce the free vram on the cuda helper card by 500mb". The live setting is now
`STRATA_PROD_HELPER_FILL_MIB=7500` (a launcher env, not a config key); every other part of the boot
is unchanged (`run/champion-pin-20261128`, `prod-config-champion-20261128.json`, `v0215`, slots 4600,
reserve 0). Measured on the boot: preflight budget 7,527.1 MiB accepted the 7,500 cap, helper **filled
3,934 slots (7.32 GiB)**, device free now **41 MiB** of 7,842 (`nvidia-smi` 42 MiB) — exactly 500 MiB
less free than the pre-change boot's 541/542 MiB at 7000. Verified by the addendum in
`bench/fault-va/out/champion-promotion-2026-11-28.md` (22:12) and by the diagnostic window's restore
(`bench/fault-va/out/diagnostic-window-2026-11-28.md` §5); identity unchanged; the completion checks passed.
Rollback is one boot at 7000. The 7000 line above and every acceptance number in this section stay as
the promotion's history.

Verified at promotion (`bench/fault-va/out/champion-promotion-2026-11-28.md`): the identity table
matched every row (pool_bytes 34359738368, trim 188 matrices / 1,474.17 MiB, layer splits 0-29 /
30-47, caches 4,291 + 5,410 slots, 11,149 resident experts, 13,427/24,576 pairs, kv-resident 4096,
supervisor generation 1 attached, stage pins 3,5,7,9,11,13,15); the four acceptance items PASS — one
real completion (16 tokens, drafts 12/12), the dec144k served-tuple tg read **29.764 / 30.005 tok/s**
(band 29.8-33.7: PASS at the floor, 0.12 % under the lowest rounded control row, disclosed in the
report §3.2), 0 faults, 0 non-finite/#879. Memory block: max_rss 37,587 / min_avail 9,155 /
max_swap 3,629 MiB; VRAM 16,271 + 16,361 + 7,313 MiB.

The trim is promoted for its measured prefill/residency gain (+26.55 tok/s cold read at **144k**
(+38.6 at 58k, n=1), 188 vs 301 matrices, 1,474 vs 2,332 MiB) and the secondary decode rows (+4.6 at 58k, +5.75 at the 144k
continuation), with the honest caveat: its completion parity is unverified (T's replies differed from
C's; temperature-0 non-reproducibility) and its primary dec144k row is below resolution (+1.0 inside
a 5.1 spread). The anchor stays OFF (the W2 parity verdict OPEN). The two fault-fix gates are
insurance (0 measured decode cost); the fault-class claim stays unfalsified. Rollback is one boot:
`run/staged-fix-pin` (`20b86c87…`) + `prod-config-staged-fix-20261127.json` untouched; the old cache
is preserved at `run/prod-staged-fix-cache.pre-champion-20261128-183534`.

The 2026-11-23 section below remains the prior promotion record.

## PROMOTED 2026-11-23 ~12:50 (operator order): the 0.2.18 port serves prod

Engine 936efcc798aab395... (run/port0218-bin/rpcw-hip/strata, the lane-pair build: ENABLE_DFLASH2=ON /
HAVE=OFF, the fork drafter) + helper 58c3ae020a7479... (run/port0218-bin/rpcw-cuda/strata-expert-helper,
sm_86), config prod-config-port0218.json (the validated window tuple: reserves 256/192, budget 36864,
spill tier off, cache dir run/prod-port0218-cache), server run/port0218-server (pinned copy of the port
tree's terminal/). Boot via launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh (defaults repointed: BIN/CONFIG/
WORK/HELPER). Verified at promotion: health ~30 s, probe finish=stop "probe-ok", "store open" (pool mode,
no whole-arena pin), helper two channels + 3,816 experts / 7.09 GiB attached. Validation basis (same day,
journal 2026-11-23): quality-gate perfect parity vs the fork (PPL 3.924=3.924, KL 0.00000, top-1 100%),
240k fill clean (239,663 tokens read at 347.0 tok/s, 0 non-finite; the 356.3 tok/s figure quoted
earlier was the truncated 182,180-token first pass), helper debut, park/restore live. The previous fork tuple
(4b8251e9 + 9d16742d, fson.json, 144/144) remains in run/fsclamp-bin + the fson config for instant
rollback via STRATA_PROD_BIN/STRATA_PROD_CONFIG overrides. The 2026-11-21 sections below remain the
measurement record for the margin ladder and the clamp fix.

Speed is not part of this promotion. No port speedup or regression is demonstrated: the only same-prompt pair
(239,663 tokens, one run per arm) read at 348.2 (fork) vs 347.0 (port) tok/s and decoded 22.1 vs 21.6 tok/s,
while reserves (144/144 vs 256/192), helper binary/fill, helper rows, server tree and cache dirs all differ.
The Phase 2 windows of the approved measurement contract decide whether an engine or server difference exists.

## Resolved 2026-11-21 23:59: the 240k non-finite logits (`#879`)

**Cause.** `STRATA_FS_SLOTS="2,8"` used to mean two slots on every card (`std::atoi`). The merge reads it as a
per-card list, so the thin-VRAM card got 8 slots (~293 MiB). That allocation happens after the expert-cache fill
and outside every reserve calculation, so CUDA1 loaded with 140 MiB free instead of 360. Below about 150 MiB free
the first stage-2 GEMM emits scattered non-finite outputs and the request is refused. The same starvation is what
stalled a 240k request at split 31 (156 MiB free, the full-card stall `#2065`).

| Fix | Artifact | 3,058 tokens | 239,663 tokens |
|---|---|---|---|
| Config, no rebuild | `prod-config-ud-iq3xxs-dflash-w4-q4_0-mixed-fs2.json` (`STRATA_FS_SLOTS=2`, margins untouched at 256/192) | pass, 360 MiB free | pass, 814.6 s at 294.2 tok/s |
| Code, `564e1dbbea` | `run/fsclamp-bin`, engine `4b8251e9e06334a8` | pass, 434 MiB free, swap clamped off | pass, 834.8 s at 287.1 tok/s |

Both produce 0 non-finite lines and the same completion the branch engine produced at the same length. Nothing is
promoted: prod's config and binary stay as they are until the operator decides. Full record:
`journal/pool-admission-fix-2026-11-21.md`.

**The swap itself, measured 2026-11-22 (A/B at equal reserves 600/600): a wash.** FS on (clamp granted the full
`2,8`, CUDA1 548 MiB free) vs FS off (CUDA1 842 MiB): prefill 290.8 vs 288.8 tok/s, decode within noise — and the
swap served **0 experts, 0 copies, 0 look-ahead landings in every pass of every arm**. It has never been observed
doing work on this rig (3k oracle legs, 240k legs, both A/B arms); its 293 MiB is pure cost. With the clamp
shipped, `STRATA_FS_SLOTS` needs no config change: it self-disables where it cannot fit and grants slots where it
can.

## What is serving

**Live as of 2026-12-09 22:27Z** (this supersedes the 2026-11-21 text below, which is kept as history): prod serves the re-read fix engine.

| Part | Path | Identity |
|---|---|---|
| Engine | `run/candidate-pin-20261209-convfix-k1/rpcw-hip/strata` | **`5248d7cf8b61a058`** |
| Expert helper | `run/candidate-pin-20261209-convfix-k1/rpcw-cuda/strata-expert-helper` | **`9d16742d5f30e9c1`** |
| Config | `prod-config-20261209-convfix-k1.json` | armed config, `exe` only changed |
| Launcher defaults | `launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh` | BIN line 42, CONFIG line 47 |
| Conversation cache | `run/prod-staged-fix-cache` | park-gain 60000, ram 2048, no adapt flags |
| Health | `http://127.0.0.1:8009/health` | 200, `loaded: true`, model `swift-1.5-ud-iq3xxs-managed` |

| Part | Path | Identity |
|---|---|---|
**Historical (2026-11-21):** nothing was serving as of 2026-11-21 17:15 — prod was stopped, and no tuple is crowned for both
workloads, because today's measurements split them:

| Tuple | Engine | Helper | Budget | Proven on |
|---|---|---|---|---|
| A — 240k-proven | `run/trial-managed-bin/rpcw-hip/strata` = **`d534e72a7369fe5d`** | **`553f3bf48219c992`**, reserve 64, fill 7400 | 40,960 (`pool_bytes=38654705664`) | 239,663-token prompt: read in ~1,102 s (≈218 tok/s), decoded, **0 non-finite** |
| B — agent-proven | `run/pool-admit-bin/rpcw-hip/strata` = **`5a699be15a515adc`** | **`9d16742d5f30e9c1`**, reserve 0, fill 0 | 36,864 (`pool_bytes=34359738368`) | a 138-request agent session, 100,291-token prompt, `timeouts=0 fallbacks=0`; **fails every 240k prompt** |

| Part | Path | Identity |
|---|---|---|
| Prod launcher | `launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh` | supervisor boot, 127.0.0.1:8009; `STRATA_PROD_BIN`, `STRATA_PROD_CONFIG`, `STRATA_PROD_HELPER_RESERVE_MIB`, `STRATA_PROD_HELPER_FILL_MIB` override the tuple without editing it |
| Prod config | `prod-config-ud-iq3xxs-dflash-w4-q4_0-mixed.json` | tuple B (engine `5a699be1`, budget 36,864) - **2026-11-21 snapshot value, superseded; see the note below this table** |
| 240k test config | `bench/ab-v0210/rpcprof/champion38g-prod-test.json` | tuple A on the prod port and sockets |
| Bisect point | `bench/ab-v0210/rpcprof/pool-a506-prod-test.json` | engine `a506e62008ba...` (end of the pool-admission suite), no verdict |
| Pack | `/mnt/srcds/ai/iq3xxs-ud` | UD, 48 layers x 512 experts, `native_experts.txt` v4 (gu 22 / d 20) |
| Helper shard | `--experts ../Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf` | the shard verified byte-equal to the UD `experts.bin` planes |

NOTE 2026-12-08: the whole "What is serving" table above is the **2026-11-21 17:15 snapshot**, not
current prod. Its "Prod config" row is accurate for that date - the file it names still has `exe` =
`run/pool-admit-bin/rpcw-hip/strata` (sha256 `5a699be1...`, verified on disk 2026-12-08). Current
prod (see the PROMOTED 2026-12-09 22:27 header at the top) runs the re-read fix engine
`5248d7cf...` with config `prod-config-20261209-convfix-k1.json`; the standing launcher's CONFIG
default points there, not at the file in that row. The anchorfix-k1 engine `76fdc2f4...` with
config `prod-config-20261208-park-gain-60000-ram-2048-armed.json` is the rollback. Do not read that
table as a description
of today.

## 2026-11-21: the 240k regression (open, blocks promoting tuple B for long prompts)

Measured on the same 239,663-token prompt, same port, `max_tokens 8`:

| Setting changed | Result |
|---|---|
| tuple A, budget 40,960, CUDA0 256 | prompt read, `done:`, **0 non-finite logits** |
| tuple B, budget 36,864, CUDA0 256 | `non-finite logits (#879) in a prompt window at position 239658 (row 0)`, 4 of 4 passes |
| tuple B, CUDA0 **704** (730 MiB free at request start) | still non-finite → VRAM is not the cause |
| tuple B, second pass reading the whole prompt through the batched path (`0 reused`) | still non-finite → the prompt path is not the cause |

The helper is not the source: the first failing pass reported `helper=reqs=0 rows=0 bytes=0`. The window is the
seven-commit pool-admission suite between `d534e72a` (built 23:47, before `1ae83e157d`) and `5a699be1` (after
`a2303f4021`); `a506e620` (end of that suite) is the zero-build bisect point and its leg was stopped at 81,920 of
239,663 tokens with no verdict. `STRATA_DBG_NAN=1` localizes a bad chunk but costs a 4× slower prefill
(65 tok/s vs 150–260), which is unaffordable at 240k.

## The knobs that make it the champion

| Knob | Value | Why |
|---|---|---|
| `STRATA_RAM_BUDGET_MIB` | 43008 | 38 GiB pool + 4 GiB outside area |
| RAM pool store | `pool_bytes=40802189312` | must appear in the boot lines |
| `--vram-reserve-mib` (CUDA0) | 256 (tuple B, measured); **640 provisional (tuple A, misread)** | the optimized pair is **256/192**: round 18ag cut 384→256 clean (card0 cache 4885→4951 slots), round 18ah pushed 256→192 with TG judges 32.0/28.7/29.4 and no shrink/LOW/stall (journal `serving-tg-reeval-split-retest-2026-11-11.md`). Tuple A's 640 was raised 384→448→512→576→640 on 2026-11-21 on a misread failure: `refilling a lent slot failed: No buffer space available` is errno ENOBUFS from the RAM pool (`ram_pool.cpp` pool_alloc), not a card out of VRAM. No margin step was ever justified by it, and a larger margin shrinks the GPU expert cache, which sends more pairs to the pool. Backing tuple A down to the measured pair is queued for the operator, not taken unilaterally |
| `--vram-reserve-later-mib` (CUDA1) | 192 | never ran low; 18ah measured it, and the FS 2,9 falsification showed 13 MiB short of the staging ring collapses a leg to 12.2 tok/s |
| `--expert-helper-slots` | 4600 | the engine's hello is authoritative; the helper's `--slots` is inert |
| helper `--reserve-mib` | 0 | the component clamps it to 64 |
| helper `--fill-mib` | 7400 | fills 3,785 slots / 7.09 GiB, `fill stopped: budget`, 250 MiB left |
| `--expert-helper-relief-hot-mib` / `-arena-cap-mib` | 2048 / 4096 | host area the helper relief may hold |
| `--kv-resident-mib` | 4096 | 12,864 B per resident cell over 12 QSA layers, 262,144 cells = 3.1 GiB |
| `--max-context` | 262144 | the context every leg must fit in |

## Known behaviour to expect

- Boot identity (2026-11-29 tuple): `RAM pool store: pool_bytes=34359738368 scratch_bytes=23998464
  usable_bytes=34335739904 ... read_window=8`. The older `pool_bytes=40802189312` line belongs to the
  2026-11-21 budget and is not what this champion boots; a boot printing it is on an older config.
- The cold fill line, expected verbatim (2026-11-29 tuple):
  `cap 14.86 of 31.98 GiB usable (lent 14.89 + ring 1.90 + blob 0.00 GiB reserved, slack 325 MiB,
  requested 0, floor 325); filled 7879 pairs = 14.86 GiB in ~10 s (0 refused, 1 skipped)`.
- CUDA0 expert cache 4,951 slots (margin 256) or 4,917 (margin 320); at margin 640 it is smaller
  again. CUDA1 4,174 slots.
- "VRAM free with everything loaded": 284 MiB at 256, 348 MiB at 320.
- **The three failure classes, with the text that identifies each** (2026-11-21; the second was
  mislabelled "VRAM" for a whole night):
  | Text | Class | Answer |
  |---|---|---|
  | `the expert source could not produce a blob` | host pool admission | code (a lease that was never given back), never a margin |
  | `refilling a lent slot failed: No buffer space available` | host pool refill — ENOBUFS only comes from `ram_pool.cpp`/the pool cache; the refill loop takes `g_pool_expert_store->acquire()` directly | code, never a margin |
  | `exit code -6` / SIGABRT | engine abort (OOM hint in the harness text) | separate investigation |
- The pool's own evidence line at a refusal:
  `managed pool: borrow refused layer L expert E: borrowers=N completed=N pending=N
  resident_pairs=N evictions=N`. `borrowers` near the pair count with `completed=0 pending=0` is a
  pin leak in the engine. `STRATA_POOL_BORROW_TRACE=1` prints the borrowing caller's frames.
- A request-level pool failure currently ends the **engine process** (`refill_issue` prints and
  returns 1), so one bad request takes every concurrent request with it. That is a defect of its
  own and is on the backlog; the fix above removes the trigger, not the amplification.

## How a new window starts

1. Derive the config from the champion with `bench/ab-v0210/rpcprof/make-cold-config.py`,
   which writes a fresh empty conversation-cache dir and a per-window elog.
2. Boot with `bench/ab-v0210/rpcprof/launch-trial-managed.sh` and the env it documents
   (`STRATA_RAM_BUDGET_MIB=43008 STRATA_HELPER_RESERVE=0 STRATA_FILL_MIB=7400`). The 8019
   trial port is retired: tests run on 8009, one at a time.
3. Do not run prod and a window at the same time: both use 8009, the launcher refuses.
4. Record numbers only from the engine's own lines, with the memory cost beside them.

## Stale, do not start from these

`launch-prod-swift15-*`, `launch-prod-swift-iq3*`, `launch-prod-arena54.sh`,
`launch-trial-iq3s.sh`, `launch-trial-r7.sh`, `launch-trial-spill40.sh` pin older builds
(v0219, v0222, v0233) or older helper reserves (156, 300, 512) and the retired 8019 split.
They are kept for history. Anything new derives from the champion instead.
