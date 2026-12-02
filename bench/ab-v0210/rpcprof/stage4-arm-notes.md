# Stage-4 arm set - the MTP-draft tuple, the helper x pipeline-windows coexistence (2026-12-02)

Authority: **bench/fault-va/out/stage4-f3-armset-2026-12-02.md** (oracle round 6: SOUND; its five NICE
items folded in at e2e55f8d04).  Plan: bench/fault-va/out/helper-pp-tg-viability-plan-2026-12-01.md,
stage 4 (plan:158, 180).  Lane report: helper-pp-stage4-lane-report-2026-12-02.md.

Base tuple: **prod-config-champion-20261202-pipe.json**, the LIVE champion (copied into this tree, the
821bc45245 precedent - "the champion config copied into the tree").  Everything in an arm is that file
byte-for-byte except the delta named below; validate-arms4.py proves it.

Generator: **ab9_mkarms4.py** (sibling of ab9_mkarms3.py).  Validator: **validate-arms4.py**.  Boot
expectations: **stage4-arm-expectations.json**, read by **stage4_check_expect.py**.  Pin:
stage4_makepin.sh -> run/stage4-pin (engine sha16 **3a29ea6e**; the engine is drafter-agnostic, the
config carries the tuple).

## THE ONE PARAMETER

ab9_mkarms4.py, module level, immediately after the imports:

    MTP_RT_DIR = "/mnt/srcds/ai/mtp/rt"

FILLED from the fetch record (bench/fault-va/out/mtp-layer-fetch-record-2026-12-02.md @ 65ba091c99;
tools/mtp_rt.py wrote experts.bin, dense.bin, dense.txt under it).  The --mtp-rt-dir <path> override
still works.  Nothing here creates or inspects anything under the path; post-fill the validator
resolves it (0 artifact-pending).

## The arm set

All arms boot through diag_boot.sh on :8009 with the trial sockets (the --boot repoint).  One line per
arm, the delta against the champion:

| arm | file | delta | role |
|---|---|---|---|
| **A0b** | arm-a0b.json | the MTP tuple + --pipeline-windows 2, helper 2 sockets, STRATA_HELPER_PIPELINE_WINDOWS=1, STRATA_MTP_STAGE0=1 | the feature, tuned placement. **THE F3 NUMBER** (read against A1) |
| **A1** | arm-a1.json | the MTP tuple, **no** --pipeline-windows at all, no coexist env, STRATA_MTP_STAGE0=1 (inert) | the only bootable feature-off form. The comparator |
| **A2** | arm-a2.json | A0b minus the helper-tier attachment: both socket keys **and** the four relief args | windows without the helper tier - the plan's design target |
| **A0** | arm-a0.json | A0b with STRATA_MTP_STAGE0=0 | separates the overlap gain from the drafter placement |
| **P0** | arm-p0.json | A0b with STRATA_HELPER_PIPELINE_WINDOWS unset | expect **exit 2** + the refusal - the kill-switch proof (a boot expectation, not a leg) |
| **A3** | arm-a3.json | A0b without --expert-helper-socket2 | one channel; expect the advisory WARNING, not a refusal (the F3 doc's optional sixth) |

The tuple delta itself, encoded once in mtp_tuple():

- remove --dflash /mnt/srcds/dflash2/artifacts/inco-dflash2-q4_0.gguf and --dflash-block 7
  (dflash + a layer split soft-offs windows at generate.cpp:6535-6536);
- add --mtp <MTP_RT_DIR>, --mtp-draft-vocab <repo>/data/draft_vocab.bin, --pipeline-windows 2;
- env: +STRATA_MTP_STAGE0=1 (mandatory on gfx906: mtp_first_default_on is gfx12-only,
  generate.cpp:2950-2956), +STRATA_HELPER_PIPELINE_WINDOWS=1 (A0b/A2/A0/A3 only),
  -STRATA_DFLASH_SAMPLED;
- STRATA_CACHE_SPILL pinned to '0' in **every** arm (round-6 NICE: at 1 the spill tier sets
  expert_cache_remote[0] before the windows check reads the helper-cache line - generate.cpp:4856-4858,
  6523, 6537 - so the feature soft-offs through the "not with the helper caches" case).

Everything else is the champion's: trial sockets/slots/timeout, the KV/prefill/reserve block,
--gpu 0,1, --layer-split 30, --spec 5, the conversation-cache block, the sampling block.

## Boot-expectation wiring (diag_boot / diag_leg)

1. Window configs (the stage-3 window's hand repoint, done by the generator):

       python3 bench/ab-v0210/rpcprof/ab9_mkarms4.py --runtime a0b \
         --out <window>/configs/stage4-a0b.json \
         --elog <window>/logs/stage4-a0b-engine.log --boot

   --boot repoints exe at run/stage4-pin/rpcw-hip/strata and the sockets at run/trial-spill40.sock /
   -2.sock.  Without it the arm's champion identity is kept (that is what the committed arm files
   carry, and what the validator checks).

2. Boot (WANT_SHA is the full sha from run/stage4-pin/SHA256SUMS; diag_boot asserts it against
   /proc/<pid>/exe on every boot):

       DIAG_W=<window> bench/fault-va/out/diagnostic-2026-11-28/diag_boot.sh \
         STAGE4-A0B <window>/configs/stage4-a0b.json run/stage4-pin <WANT_SHA>

3. Check the boot's own words (read-only; no boot, no port, no process):

       python3 bench/ab-v0210/rpcprof/stage4_check_expect.py a0b \
         --console <window>/logs/stage4-a0b-engine.log --helper <the supervisor's helper_log> \
         --engine-sha <the identity record's sha256>

   --console takes the arm's ENGINE ELOG (set by --runtime --elog), never the boot console: engine
   stderr lands in the elog (server.py:1332/1363-1364), while the boot console carries only the
   launcher's own output (sep-trial-launcher.sh:162-163) - absent-patterns would pass VACUOUSLY
   against the console.  p0's refusal is likewise read from the elog.  (Oracle round 9 fix 2.)

   Per-arm expected lines (exact engine literals, from generate.cpp / helper_main.cpp at HEAD):

   | arm | must appear | must NOT appear |
   |---|---|---|
   | A0b | ARMED notice; serve line ("two verifiers per stage, 2 stages overlap across windows"); helper listening + second channel listening | one-channel warning, refusal, serial fallback, placement note, "runs without the draft layer" |
   | A1 | helper listening + second channel listening | ARMED, serve line, refusal, one-channel warning, placement note, serial fallback |
   | A2 | serve line; helper listening + second channel listening | ARMED, one-channel warning, refusal, placement note, serial fallback |
   | A0 | ARMED, serve line, **placement note**; helper lines | one-channel warning, refusal, serial fallback, "runs without the draft layer" |
   | P0 | the refusal "--expert-helper-socket: --pipeline-windows>=2 is excluded (two decode stages, one channel)"; engine exit 2 | ARMED, serve line, one-channel warning, placement note |
   | A3 | ARMED, serve line, **one-channel warning**; helper lines | refusal, placement note, serial fallback |

   The serial fallback line ("the GDN snapshot of stage N ... does not fit; the decode stays serial",
   generate.cpp:13491-13493) is the silent degradation class the F3 doc names: an arm that prints it is
   not a windows arm, whatever its config says.

4. Legs: DIAG_CONFIG=<config> diag_leg.sh STAGE4-A0B <pp58k|dec144k|tg120k|tg200k>; stop with
   diag_stop.sh.

### P0 is a boot expectation, and it loops

diag_boot.sh waits 900 s for health and will report NOT HEALTHY - for P0 that verdict is the
expectation.  Read the refusal out of the boot console, then diag_stop.sh: the pair supervisor restarts
both on any peer death, so an unattended P0 repeats the refusal (and re-fills the 3080) every cycle.
The refusal is the result; health is not expected.

## Soak discipline (carried from the F3 doc)

- Sampling: temperature 1.0 / top_k 20 / min_p 0 / **repetition_penalty 1.0**.  A request carrying a
  repetition penalty decodes serially (generate.cpp:22427-22436); cap 1024.  The arm configs' sampling
  block is the champion's, and validate-arms4.py hard-fails any drift from it.
- STRATA_MTP_STAGE0=1 is mandatory on gfx906, not optional (see above).
- Memory, named per arm and never reported apart from speed:
  - **160 MiB per stage card** - the second verifier's arena (kPipeWindowMib, generate.cpp:6783);
  - **96 MiB** - the GDN snapshot estimate (kPipeSnapMib, generate.cpp:6784; the actual allocation is
    2 x gdn_snapshot_bytes on the first stage's card);
  - **1000 MiB** - the drafter (kDrafterMib, include/strata/program/stage_reserve.hpp:19) on the
    **first** card for A0b/A2/A3/P0 (mtp_first), on the **last** card for A0 and A1.
  A0b vs A1 therefore differ by exactly the 160/96 window terms plus the drafter's move - a clean A/B.
  The champion's dflash footprint is unpriced today (generate.cpp:5805 prices only --mtp/dflash2), so no
  memory row is comparable to the champion's.
- Venue: the game-coexistence profile; boot-state confounds (swap residue, page cache, the cards' dpm)
  named per boot.

## What the F3 doc specced that this arm set changes or cannot carry

1. **A2 as written is not bootable.**  The doc's A2 row is "A0b minus the expert_helper_socket/_socket2
   keys".  With the relief block still in the args the engine exits 2 - --expert-helper-ram-relief
   requires a socket (generate.cpp:5366-5372), and --expert-helper-relief-arena-cap-mib requires the
   relief (:5389-5393).  So A2 also drops --expert-helper-ram-relief, --expert-helper-ram-relief-packs,
   --expert-helper-relief-hot-mib 2048 and --expert-helper-relief-arena-cap-mib 4096.  The intent
   (windows without the helper tier) is preserved; the validator's invariant names the extra four args,
   so the change is visible.  The helper PROCESS still runs and keeps the 3080's fill - "no helper tier
   attached", not "no helper process".
   (The task brief paraphrased A2 as "no helper socket2"; that is A3's form, and it would make A2 and
   A3 the same arm.  The doc's A2 is the one carried here.)
2. **The MTP-load line exists and is asserted.**  mtp.cpp:534-539 prints "strata mtp: draft layer
   loaded, ..." on every successful load (the main call at generate.cpp:7943; the shared per-slot path
   prints "strata mtp: shared draft weights, ..."), so MTP_LOAD is a REQUIRED pattern on the five
   non-p0 arms.  p0 exits 2 at the scope check (:5359-5361) before mtp.load is reached, so the line
   must NOT be required there.  (Corrected per oracle round 9: the original "no load banner" claim
   was false.)
3. **The F3 gate denominator is unreachable by construction** (the doc's own finding): A0b vs the
   champion's 42.3 / 35.6 tok/s reads about -50%, all of it the drafter swap.  This arm set carries the
   two legitimate comparisons (A0b-vs-A1 the F3 number, A0b-vs-A2 the design target).  The gate rewrite
   is operator decision D2 and is not decided here.
4. **The fetch is done.**  Every --mtp value is /mnt/srcds/ai/mtp/rt (filled from the fetch record
   @ 65ba091c99; the arms regenerated, the validator 0 artifact-pending).  The arms keep the
   --mtp-draft-vocab FLAG form: oracle round 9 ruled both forms boot (mtp_first_ok takes the flag,
   generate.cpp:6477-6487; the loader mtp.hpp:283) and the flag form is robust if the rt copy is ever
   re-packed or removed; oracle round 10 verified the equivalence independently.

## Validation run

    python3 bench/ab-v0210/rpcprof/validate-arms4.py        -> PASS (0 artifact-pending arms, post-fill)

It checks, per arm: JSON parses; the config is the champion plus exactly the declared delta (top-level
keys, argv flags+values, env keys); value forms and the pinned STRATA_CACHE_SPILL=0; the champion
identity (exe, port 8009, gpu, split, slots, timeout, cwd, sampling); every absolute path (the --mtp
artifact resolves post-fill); the bootability chain above; and the five arm-vs-arm invariants.
