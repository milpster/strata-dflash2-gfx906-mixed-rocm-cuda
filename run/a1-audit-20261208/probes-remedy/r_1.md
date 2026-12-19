# Operator report - the 2026-12-07 autonomous window (drafted while lanes finish)

## The headline question: did the prompt-processing / anchor fix work?
NO as an "anchor-consume" fix - and the reason is now proven, not guessed:
1. The gen-end anchor (74657 tokens) is STRUCTURALLY unconsumable for any next prompt
   shorter than it (best()'s p<n gate). The anchor only ever serves longer continuations.
2. The production loss is the 16k-LADDER GAP: 14256 re-read tokens, ~13745 between the
   59696 rung and the true shared prefix - a consumable anchor would not have recovered them.
3. The production app DIVERGES inside the prompt body (two independent published
   generations fail the token test at the same floor; conv-808's own 73947 checkpoint
   rejected BELOW 73947). Candidate causes: history compaction, system-prompt/tool-list
   churn, non-deterministic history. QUANTIFIED (the 1746-park tuple table, frozen snapshot,
   parent-verified): 98.2% of consumable turns reuse less than the anchor (avg gap 12852
   tokens; avg R/n 0.785); 106 turns reuse nothing; the worst-5 gaps are FULL misses at
   ~200k-token conversations (R=0 with n=A+5). CLASSIFIED 2026-12-07 (frozen-snapshot
   forensics, the classifier lane): ALL 106 R=0 turns are LIVE WAKES reading 0 against an
   INTACT published disk generation - no restore fired on the turn; restart/conversation-switch/
   full-rewrite are all REFUTED (park and consumer ADJACENT, n-anchor in {5,7}, prefix intact);
   eviction is the elimination survivor but NOT proven the trigger (conv-185: evicted=0 yet R=0;
   park-line counters near-identical to reuse turns). 38/106 were followed by a restorable
   checkpoint; cost 4.21 GPU-hours; candidate cures = a per-conversation pin + the live wake
   consulting a matching published .sess. Full table: files/docs/2026-12-07_prod_app_no_reuse_
   turns_classification.md (106 rows). Final ticket: bench/fault-va/out/prod-app-history-
   rewrite-ticket-20261207.md
4. The engine is NOT exonerated on the disk path: the live soak proved the IN-SESSION
   chain reuses the turn boundary (99.8% reuse, -91% wall for a faithful client), but
   ZERO disk restores occurred in the soak - the disk-path turn-boundary question is
   OPEN and is what the in-flight fixer lane's measurement vehicle (the best() trace)
   will settle with K from a real session replacement.

## Your decision pending: the 2*lent reserve default
- Safety (why it exists): it removes the pool-ENOBUFS refusal at the final lent refill.
- Measured cost (the tps leg, identity exact-sha clean): pp80k prefill +4.24% SLOWER
  (read 491.1 vs 511.5 tok/s; 178.414 s vs 171.157 s; the variance floor is 0.22%).
- Mechanism: 2*lent reserves 29.78 GiB -> cold-fill cap 0 -> 0 resident pins vs the
  champion's 7888 (the predicted -25.9% resident experts, measured live as ~4% prefill).
- Options: (a) keep 2*lent + accept ~4% prefill-read cost; (b) revert the default to
  1*lent, keep the cap==0 clamp + asymmetry fix (both steps-0/0b-verified live); (c) 2*lent
  off-by-default behind a knob. The agent promotes nothing; the evidence pack is journaled.

## Window verdicts (all journaled, commits pushed through 14ace3a5f1)
- Steps 0/0b: PASSED - the 2*lent reserve live (cap 0, 0 refusals), the cap==0 clamp
  held (fill-nothing, not fill-until-refuse), both legs byte-identical output.
- The tps leg: identity MATCH (ad834eb05... exact), speed -4.24% (above).
- P2a parity legs: DEFERRED - a harness defect, NOT an engine defect, now ROOT-CAUSED
  (explorer verdict parent-verified on every claim): the GPU test binaries are fine (their
  code objects are byte-identical to the engine's) - ctest registers them with NO
  ENVIRONMENT property, so they inherit the shell and load a MIXED runtime stack (ROCm
  7.15's libhsa-runtime 1.21 under HIP 6.1's libamdhip64), which rejects the bare-gfx906
  code objects at first kernel launch. This box already root-caused the same symptom
  (docs/work/MIXED_P2_REFERENCE.md:216). There was never a green build-906 engine run to
  explain - prod serves the 2026-12-01 pin (6e2b48f4), and the build-906 engine bytes
  (31b40ec36e) DID serve cleanly under the canonical env in this window's boots. Fix brief
  with candidates F1-F4 written (bench/fault-va/out/p2a-harness-env-fix-brief-20261207.md);
  oracle round 1 in flight; the fixer is serialized behind the anchor fixer (same branch);
  the 3-arm GPU env confirm + the P2a legs re-run in a parent-owned window after.
- Prod: restored on the champion pair (engine 6e2b48f4 / helper 9d16742d), anchor env
  armed, verified serving with real completions.

## Traps recorded this window (so they are never paid again)
- A detached prod boot from a code-mode call MUST use setsid (nohup alone: the call's
  process-group teardown TERMed a boot at 29 s of fill).
- The prod engine's serve lines go to the CHAMPION log (config log field), not the boot
  elog; engine stderr vs elog confusion burned grep time twice.
- The parent shell's empty CUDA_VISIBLE_DEVICES hides all GPUs (always env -u).

## Landed since the draft (all oracle-reviewed, all pushed)
- THE ANCHOR LANE IS CLOSED - APPROVED: the fixer delivered 4 commits on helper-ipc-diet
  (the opt-in best() trace M1 + the diag_boot allowlist M2 + two regression guards: the
  park->restore->park nesting and the turn-boundary pair); the oracle's round 3 approved
  every item as FINAL (344 insertions, 0 deletions; guard 3's rung-nesting form ruled
  stronger than the literal one). What remains of the anchor lane is the K measurement
  (M3) - an operator-fired window whose runbook is armed:
  bench/fault-va/out/m3-disk-restore-trace-protocol-20261207.md. The fresh engine build
  carrying the trace exists (build-906/strata sha f2d6d2369b..., the champion ldd shape
  under the canonical env); arming the trace at boot is one export. The lane reopens only
  if K shows the boundary rung is indexed and rejected - that would make C2 (the
  turn-boundary publish/pin) the next build.
- THE P2a HARNESS-ENV FIX: the oracle's round 1 landed as a tightened spec - the fix is
  ENVIRONMENT_MODIFICATION (additive; a second ENVIRONMENT property would replace the 15
  existing ones), the root cause refined to the 7.15 hsa-runtime under the 6.1/6.4 HIP
  stack (the 6.4.4 libs are byte-identical to 6.1.0's; HSA_OVERRIDE was present in every
  failing run and is not the cause), and the fixer is implementing it now. After it: the
  parent-owned GPU window (the 3-arm env confirm with shell-provenance recording, then the
  deferred P2a legs).
- THE W2 PARITY WINDOW'S ROUTE C IS FULLY ARMED: all four diag_boot keys are allowlisted
  (GEN_ANCHOR, DISK_BEST_TRACE, STATE_HASH, CKPT_REREAD) - the last two are presence-parsed
  in the engine, so the arm accepts only 1 (a set 0 would bind silently on). The window
  fires when the branch and lanes settle.
- A NEW DEFECT LANE WAS RULED: the CPU test target silently rots (an unconditional
  cuda_runtime.h include in conversation_copy.hpp since 2026-10-09; binaries stale since
  11-20) - queued behind the P2a fixer on the same branch.
- THE FULL ORDER-2 PREP ARC LANDED AND RULED: every item's brief now carries its
  oracle ROUND 1 RULING, all parent-verified on disk - P3 (the free chain-bench pre-check
  rides the P2a window and will likely refute the item before any fixer is spent), P8
  (gate-only change + the F3 production abort bug), conv-copy (LANDED, oracle-APPROVED,
  pushed), F1/F2 (LANDED AND ORACLE-APPROVED: the verdict-table extraction + the two
  rewords, byte-exact 208/208; the review approved the substance and caught two
  documentation defects - a wrong test citation and two stale pin references -
  both fixed in place, the amended pair re-verified 8/8 gates, the engine pin
  moved to 7acf5f248ea92819 (the F1/F2 lane's move), and the P8 wave64 lane
  moved it a third time to 37963ec2d8584560). The P8 fixer DELIVERED its three
  commits - parent-verified (10/10 gates, the new pin recorded); the GPU window
  legs (parity -> abort -> bench -> A/B -> the 6h soak) are the parent's next step, and P2b (RULED PREP-READY: the review found a fourth compile guard, a second
  raw-PTX hazard, and that the IL family's real per-shape baseline harness does not even
  build on this config - all recorded as the fixer spec; the lane stays gated on P2a's
  window numbers, where a new one-boot "before" measurement now rides). P4's verdict is
  in your decisions below.

## Two pre-existing defects found during the reviews (no action needed now; their fix lanes own them)
- Setting STRATA_QIL=1 on this gfx906 build with 2-4 expert columns hits a "CUDA only" stub throw
  today and it is swallowed as a verify-layer failure - the guard macro is scoped to one file
  (dflash2.cpp) and never defined for the verify path. The queued MMVQ-IL port fixes the pairing
  as part of its spec (it is a small compile-time guard, not a production hazard: the default is off).
- A never-built real-CUDA configure directory (build-cuda-check) still has its dflash test targets
  resolve the test-only CUDA stub instead of the real toolkit headers - the earlier fix covered the
  HIP path only. Static finding, nothing built there, recorded as a follow-up note.
- A third, already in your decisions: the two test binaries loading both libamdhip64 .so.6 and .so.7
  (undefined behaviour; the link-flag cure is your call).

## A decision waiting for you: P4 as specced is EMPTY (the tile table is already ours)
Parent-verified: mmq-config-gcn.cuh is NOT castagna's file - it is upstream llama.cpp
(commit c8edceb06, #27841), already in our pinned ggml, and the host+device dispatch
ALREADY routes gfx906 to it (mmq.cuh:230-233; common.cuh:95; vendors/hip.h:183-192).
The adoption plan's two quoted rows are IDENTICAL to ours, and the row our prefill legs
actually run (IQ3_XXS J=64: 512/2/128/64) is exactly what a STRATA_MMQ_GCN_TILE knob
would "switch" to - the delta is ZERO. Routes: (a) close P4 as "already upstream,
nothing to port" (recommended; the evidence pack is on disk:
files/docs/2026-12-07_p4_gcn_mmq_tile_evidence_pack.md) or (b) re-scope it to OUR OWN
IQ3_XXS tile tuning at J=32/64 - a new measured A/B, no longer castagna-derived.

## A decision waiting for you: the castagna source is not on this box
Parent-verified (08:0x): NO castagna checkout exists here - no directory, and the symbols
its plan rows name (router1_topk_bf16, router1_dpp, GGML_CUDA_ROUTER1) appear ONLY in the
adoption-plan document itself, never in any source file. Two ORDER-2 items pin acceptance
criteria to that source: P3 (the fused router's bitwise normalisation-order match) and
possibly P4 (the MMQ tile table's exact rows). The plan text is a SUMMARY, not a
transcription - pinning bitwise contracts to a paraphrase is unsound, so the lanes do not.
- PATH A: you obtain the castagna source (an external fetch - a provenance/licensing
  question only you can settle). Unblocks the plan-as-written criteria.
- PATH B: the agents re-derive the guards from our OWN measured behavior (P3: our
  two-launch accumulation + normalisation order, verified bitwise fused-vs-two-launch;
  P4: the tile geometry as a measured A/B, not a transplant). Castagna becomes
  inspiration (the gfx906 DPP idea), not spec. UPDATE (the P3 oracle round 1, landed
  09:2x): PATH B was ruled SOUND and PRIMARY - the normalisation order is written down
  in our own kernel (native_router.cu:89-91), so nothing in the contract is
  un-derivable. NOTHING BLOCKS ON YOU: PATH A is now optional, worth it only if you
  want castagna's DPP idea as a reference. P4 no longer cites castagna at all (see the
  P4 decision above - the tile table is already upstream ours).

## In flight (host-notified)
- The P2a harness-env fixer LANDED and is parent-verified (2 commits pushed on
  helper-ipc-diet): every kernel-launching GPU test now registers the loader env of the
  ROCm the build actually linked (166 tests, none missing; additive - no existing test
  env was replaced), plus a fail-fast ctest guard that records shell provenance every
  run. The engine binary did not move (a test-property change needs no relink). A NEW
  small decision for you, found by the fixer and verified by me: two test binaries
  (fusions_parity, route_resident_parity) link BOTH the 6.1.0 amdhip64 AND a stray
  distro libamdhip64.so.7 - a pre-existing link-flag issue from 2026-12-06, neither in
  the P2a confirm set. SCOPE CORRECTED by the oracle review (measured from the guard's
  own record): each of the two carries FOUR outside libs from /opt/rocm/lib (amdhip64
  .so.7, comgr .so.3, two sysdeps), and loading .so.6 and .so.7 together is UNDEFINED
  BEHAVIOR, not cosmetic. They are now barred from every confirm set in writing, and the
  defect is filed as its own lane; the cure is a link-flag change (your call; harmless
  to defer - the guard documents them as loud exceptions, never silent waivers).
- The P2a implementation's oracle review returned APPROVED - the lane is fully closed
  (brief -> fixer -> parent-verified -> oracle-approved) and the GPU confirm window is
  fully prepped, waiting only for the prod-riding classifier to finish (prod never comes
  down mid-subagent). The review added two measured window disciplines: the three env
  arms must run as direct binary invocations (the new test env would defeat the
  reproduce-the-defect arm), and one extra sentinel leg (a single ctest) watches the one
  real hazard the fix introduces for three non-confirm tests that resolve the stock
  rocblas instead of prod's custom build.
- The conv-copy CPU-guard fix LANDED and is parent-verified + pushed (helper-ipc-diet
  at d05009fd7a): one commit, exactly the test-only shim + the 5 CPU test include dirs,
  zero engine delta by construction and by measurement (the engine pin held). My own
  9-gate verification re-ran the full clean rebuild: every CPU conversation test now
  builds and passes with NO CUDA toolkit on the machine (32/32 and 31/31 tests green;
  zero /usr/local/cuda references in the new build tree vs 113 in the old workaround
  dir it retires). I also chased the one thing the gate script under-checked - whether
  the richer shim could shadow the real GPU header in the GPU build tree - and closed
  it: the new stubs sit only in the CPU branch of the existing guard; the GPU path is
  byte-identical to the last green build. Its oracle review returned APPROVED (no code change; three record corrections - the fix's runtime surface is compile-and-link only, which is correct for a build fix, and the shadow closure holds for every future reconfigure by the build dependency graph). The F1/F2 fixer now fires as the next serialized lane.
- The ORDER-2 evidence arc LANDED. P3's oracle round 1 returned CHANGES and the ruling
  is applied: PATH B primary (our own kernel's written-down normalisation order is the
  contract), the measured path corrected to the spec-5 verify window, and a FREE
  cost-ceiling pre-check (the chain-bench mode-1/2/3/8 bracket) now rides the P2a GPU
  window - it will likely REFUTE the item (the arithmetic ceiling is ~+0.25-0.5% against
  the +1.0% gate) before any fixer lane is spent. P8's oracle ruling LANDED and reshaped the
  item: NO wave64 body rewrite is needed at all (the gfx906 compat header already maps
  every shuffle to a 32-lane contract - the tree's own header says wave64 rewrites are
  "separate, measured changes"), the change is one gate line, and the review FOUND A
  PRODUCTION BUG the plan never mentioned: the persistent read's abort path returns
  success unconditionally and never clears its abort word - one abort poisons every
  later read, silently serving partial output for the rest of the process. The fix
  ships with the gate change, and a forced-abort test (which fails today, proving the
  bug) is mandatory before any soak. P4's verdict is in (as specced it is
  EMPTY - see the decision above). P2b's brief is WRITTEN and gated: its go decision is a
  threshold comparison (>=5% n4/n8 on the S0 spine, the plan's own falsifier) once the
  P2a window's baseline numbers land; the port carries exactly one real hazard (an
  unshimmed PTX load family) and one hard rule - the quantizer lands WITH the kernels or
  the port does not land (without it, every 2-4 column request would throw).
- The 106 no-reuse production turns' classification (eviction churn vs identity
  mismatch) - the last open question in the app-side ticket's evidence.
- The conv-copy CPU-guard lane is RULED and SPEC'D (its oracle round landed): the fix is
  a TEST-ONLY shim extension - the house precedent already on disk from the dflash lane -
  plus five include-dir lines, with ZERO engine delta by construction (no production file
  is touched at all; the original brief's header-guard analysis was aimed one file too
  high - the real blocker is conversation_file.cpp's own CUDA calls). The lane is queued
  behind the P2a fixer and fires the moment it lands.
- The F1/F2 post-window lane is RULED and SPEC'D (its oracle round landed): the tests
  become a small verdict table extracted into the existing CPU testable header (the
  timeout hop was already green in the socket tests - the review found only one real
  gap), plus the F2 reword and a consistency fix to the third refusal string. One
  correction the review made to my framing: the rebuild moves the engine sha, which FOUR
  armed documents name as a hard precondition - the fixer lands the change, rebuilds
  once, and updates all four in the same push (a stale reference would stop the P2a
  window for nothing). The lane is serialized behind the P2a fixer and the conv-copy
  lane, and its verification script is pre-staged.

## Queued behind those
- The C2 turn-boundary publish/pin candidate (ONLY if K justifies it; constraints priced
  in the brief); the W2 parity window (scripts verified present); the F1/F2 seam tests +
  error-text fix (serialized on the same branch); P2b/P3/P4/P8 per their gates.

## 2026-12-07 evening - three new facts

- P8 lane ORACLE APPROVED (0 blockers, 5 notes). The width-32 wrapper edit
  was R3-specced all along; the earlier "unreported deviation" framing was
  my error. Remaining lane work is GPU-only: parity -> abort -> bench -> A/B
  -> 6h soak, plus two cheap hardenings the oracle suggested (N1: clear all
  64 barrier words; N5: one header-comment line). BLOCKED: see below.
- P2a GPU confirm window STOPPED on its escalation condition and found a
  SECOND, DEEPER DEFECT: every build-906 test binary (including the fresh
  P8-built ones) embeds only plain `gfx906` code objects, while the runtime
  requests `gfx906:sramecc+:xnack-` - "invalid device function" on first
  kernel launch. The env layer is real (arm 1 reproduced exactly, hsa
  9b7286c0), but a fatbin/ISA-matching defect sits beneath it in the test
  binaries. The engine binary itself runs kernels fine - the
  engine-vs-tests asymmetry is the core mystery. This blocks P2a's
  remaining legs, P2b's gate, P3's pre-check, AND the P8 GPU legs (all
  launch kernels through build-906 test binaries). A new explorer lane is
  dispatched to root-cause it.
- A parent-caused prod restore incident, recovered within the window: the
  P2a teardown fired a STALE launcher (its own header says STALE 2026-11-21)
  pinning v0219, which crash-looped at weight-load. Record corrected: v0219
  is NOT the champion. Prod was restored through the anchor-armed champion
  launcher (engine 6e2b48f4 = candidate-pin-20261201, helper 9d16742d,
  anchor env live, health 200 + completion probe verified). Lesson learned:
  verify the restore launcher against the champion log's LAST boot line
  before firing.

## 2026-12-07 (later) - the anchor fix verified live + a contained hazard

- THE PROMPT-RE-READ FIX (STRATA_GEN_ANCHOR=1) IS VERIFIED LIVE AND WORKING:
  a deliberate 21,153-token probe fired the anchor line ("anchor at 21168
  tokens ... 20 tail tokens a continuation re-reads no more; pair captured"),
  and 132/132 anchor firings on live traffic all pair-captured, zero below
  the 16,384 gate, zero RAM-floor refusals. The engine's identity was
  verified via /proc (6e2b48f4, the champion pin) with the anchor env live.
  A measurement lane is now computing the reused-fraction shift against the
  12.08% baseline; the early continuation lines already show reused counts
  at the rung ladder (10,519) and the anchors remove the generated-tail
  re-read. This closes the apply doc's last open verification step.
- A PROD-FILE HAZARD WAS FOUND AND CONTAINED: the launcher's boot-path
  binary (run/candidate-pin-20261201-upstream-ports/rpcw-hip/strata) was
  silently replaced at 07:57 with an unknown build (sha f22a05f8, matching
  NOTHING on the box) while the running engine kept serving the champion.
  A restart would have booted the unverified binary. The champion was
  restored from the running process's own /proc/<pid>/exe (sha verified
  6e2b48f4), the intruder preserved for forensics. The writer is not
  identified - no CMake install target, no git commit, no script in the
  window touches that path. Forensic passes continue; treat the path as
  watched.

## 2026-12-07 (evening) - the "ISA defect" was device visibility, and it is FIXED

- THE BLOCKER THAT STOPPED THE GPU WINDOWS IS ROOT-CAUSED AND CLOSED. The
  build-906 test binaries were never misbuilt: plain-gfx906 code objects are
  spec-compatible with the gfx906:sramecc+:xnack- agent name (a build-906
  engine has launched kernels from the same family while printing exactly
  that agent name). The real cause: with no device-visibility filter, the
  HIP runtime enumerates every node on the box - including the renoir iGPU -
  and the first kernel launch fails with "invalid device function". The
  engine never hit it because every boot carries --gpu 0,1 with the
  visibility variables set. A four-probe set proved it live: the failing
  binary PASSES with HIP_VISIBLE_DEVICES=0,1 (and without the HSA override),
  and fails again the moment the filter is removed.
- THE FIX LANDED (commit d8c4832ef8, helper-ipc-diet, pushed): the ctest
  registration now sets HIP_VISIBLE_DEVICES=0,1 and CUDA_VISIBLE_DEVICES=0,1
  on the same 167 kernel-launching tests that already get the ROCm
  library-path prepend, behind a cache variable (empty = no restriction,
  for other machines). Nothing else changed; the engine pin is unmoved.
- WHAT THIS UNBLOCKED, ALREADY RUN AND GREEN: mmvq_multi_parity PASSES
  through ctest (it failed its first launch at the window);
  iq_multi_parity --bench passes with 0 failures - its recorded baseline is
  the P2b gate input (CORRECTED 20:1x, oracle-recomputed from the bench
  table: the 32.8% is the DECODE SECTION ONLY, 11,267.1 -> 7,573.3 us, 43/48
  per-column wins; the grouped/MoE section REGRESSED 5.3% (14,423.9 ->
  15,182.0 us, 22/30 wins); all sections combined 11.4%; three IQ2_XS rows
  regress >25% - the earlier '32.8% whole-round' phrasing here was an
  over-claim);
  gdn_chunk_parity skips on its own hardware gate (shared memory below the
  kkt stage's need - benign, exit 0). The P8 parity gate, the off control,
  the forced-abort contract and the oracle's N1 residue check ALL PASS -
  the P8 lane's functional contract is fully green ahead of its window.
- STILL NEEDS THE QUIET WINDOW (opens when the running measurement lane
  returns): the P3 chain-bench pre-check legs (the bench OOMs against the
  live engine), the P8-3 bench + A/B legs, then restore-prod through the
  named anchor-armed launcher. The 6-hour soak stays a separate operator
  decision.

## 2026-12-07 (evening, cont.) - the anchor fix's first measured AFTER-state

- THE FIX FIRES CLEANLY AND COSTS NOTHING ON THE SMALL PATH. In the first
  hour after the anchor-armed boot: every anchor pair-captured (16 at the
  measurement read, 27 minutes later at the parent re-read - the ratios
  identical), a flat ~176 ms per anchor, a constant 40 MiB sidecar, zero
  anchors below the 16,384 gate, and the sub-16k decode rate is
  byte-for-byte the pre-fix band (median 34.2 tok/s on both) - no
  regression signature.
- THE SAVINGS EFFECT NEEDS MORE TRAFFIC TO MEASURE. The honest read: one
  hour of data is dominated by a single long conversation and small
  requests; the whole-round read-fraction shift is not interpretable yet.
  The early signature is present and pointed the right way: the first
  continuations after an anchor re-read only their ~2,400-2,500-token
  deltas (reusing 26,903 tokens - more than the anchor itself holds).
  A re-measurement after a fuller traffic day is queued.

## 2026-12-07 (evening, cont.) - the anchor fix's second measured read (13 h)

- The re-measure (the same validated parser on the live region): 38 requests
  now (27 at the first read), 34 continuations. The anchors stay perfectly
  clean - 27/27 pair-captured, zero new since the first read (the added
  traffic was continuations of already-anchored conversations), flat ~176 ms
  per anchor, constant 40 MiB sidecar, zero below the 16,384 gate, and the
  sub-16k decode band unchanged.
- The structural finding that matters: every continuation of the anchored
  conversation reuses exactly the anchor pair's 26,903 tokens and re-reads
  only its post-anchor delta. The in-RAM cache does not hold the conversation
  tail between sparse requests - the anchor pair IS the restore path. Without
  it those requests would re-read everything.
- The whole-round savings number is still not honestly measurable: the
  region is two conversations (one anchored, one below the gate by design),
  not comparable to the 12.08% baseline's traffic mix. The effect verdict
  needs a comparable-mix day; the parser is on disk for the next read.

## 2026-12-07 (evening, cont.) - the oracle verdicts + what they changed

- THE diag_boot --set-arg REVIEW (the W2 parity tuple's injection): APPROVED on
  the commit itself (the append-only chain verified end-to-end by the oracle),
  but it BLOCKED the W2 control arm as planned - the control leg with no env
  keys would print no state hash at all, so the parity comparison would have
  nothing to compare. FIXED in the W2 runbook: the treatment variable is the
  anchor flag ONLY; the three measurement instruments (state hash, checkpoint
  re-read, disk-best trace) run IDENTICALLY in both arms. The oracle's
  residual-hazard list (eight items, the largest: the re-boot bypasses every
  harness proof, so the manual post-boot checks are now written into the leg
  protocol) landed as leg requirements.
- THE W2 leg-2 vehicle, corrected and verified live: the benchmark driver
  provably cannot send the faithful multi-turn request its leg needs (its own
  template guard refuses it), so a small body builder was written; the live
  server accepted the bare three-turn body (HTTP 200, real generation). The
  leg-1 corpus is the proven pinned pp239k file (~81k tokens, ~5x over the
  anchor gate).
- THE "ISA DEFECT" REVIEW: CHANGES REQUIRED - the root-cause call stands
  (device visibility, not the code-object ISA; the probe differential was
  decisive), but two surgical defects in my registration fix are being fixed
  now: it silently overrode one test's intentional CPU-only isolation, and its
  default baked this box's two-GPU topology into every downstream build (the
  fix: default empty, this box sets it explicitly). The oracle also recomputed
  the P2b baseline claim - the "32.8% faster whole-round" was the decode
  section only; the MoE/grouped section regressed 5.3%; all sections combined
  11.4% (corrected above and in the record).
- A CONSOLIDATED WINDOW-ORDER DOC now exists: one document carrying the full
  leg order (stop-prod -> P3 chain-bench -> P8 legs + the P2b spine numbers ->
  the W2 parity arms -> the restore through the named launcher), the open
  conditions, and the decisions it feeds. The window opens when the two fixer
  lanes and their oracle re-reviews clear.

## 2026-12-07 (night) - window readiness: everything armed, three lanes still out

The window-prep is now complete in the fullest sense. Nothing in the window plan
is left vague: every leg's input, command, vehicle, interface, boot artifact and
digest is pinned and verified before the window opens.

- A one-pass READINESS MANIFEST ran green and is now persisted as a script
  (bench/fault-va/window-readiness-manifest-20261207.sh): 19 of 19 artifacts
  present, all three digest gates matched (engine 37963ec2, helper 9d16742d,
  corpus 210b16b3), prod healthy throughout. The window opener re-runs exactly
  this script before opening (it exits 0 only when everything is green).
- The P2b DECISION LEG (F5, the S0-spine numbers) is fully armed: the acceptance
  set is the committed quality-gate set (5 segments x 4 prompt lengths = 20
  prompts, pre-tokenized, no tokenizer dependency at window time); the firing
  route is the proven campaign route (its own engine session, the 20 prompts as
  raw-id lines, the per-window-width cost readout printed at session end); and
  the three arm configs (window 1, 4, 8) are authored, validated and committed -
  derived from the live champion tuple, one flag pair each, binaries pointed at
  the digest-frozen pin copy so the in-flight registration fix cannot move them.
- THE P8 A/B BOOT PIN was created and digest-verified ahead of the window (the
  fresh build plus the champion helper, the proven pin-dir structure) - the
  window opener skips creation and only re-verifies the digests.
- THE diag_boot HARDENING LANE came back and passed parent verification (both
  commits in exact scope; the 52/2 selftest with both failures proven
  pre-existing; the value-check holes closed and live-tested). Its one missing
  evidence artifact was the test suite's own doing: the suite wipes its fixture
  root on every run, which had deleted the artifact after it was produced. It
  was recreated, passes 4/4, and now also lives at a tracked path the suite
  cannot wipe. Its oracle re-review is in flight.
- One self-correction: an earlier note called the F5 boots "non-serving". They
  are serve-mode sessions that speak stdin only and bind no port. The rule that
  the engine serves on 8009 is not implicated.

The window opens when the three remaining lanes clear: the diag_boot oracle
re-review, the registration-fix (B1+B2) lane, and the family comparator riding
prod. The order, gates and restore route stay exactly as the consolidated
window-order document carries them.

## 2026-12-08 (night, cont.) - what is in flight RIGHT NOW (replaces the old In-flight list)

Three things are out, all host-notified; everything else is done and pushed:

- THE B1+B2 REGISTRATION FIX LANDED and is parent-verified and pushed
  (helper-ipc-diet at 00fb5e2b25): a test's own device visibility is never
  overridden (the one test that sets CPU-only isolation keeps it - verified
  line by line in the generated test file), the two-GPU default became
  opt-in (this box's cache sets it; every downstream build is
  byte-identical), and the guard now refuses any conflict before it can
  ship. Its oracle re-review is out.
- THE diag_boot HARDENING LANDED and is parent-verified (the value-check
  holes closed and live-tested, the argv proof, the test coverage); its
  one missing evidence artifact was the test suite's own fixture wipe -
  recreated, verified 4/4, and now also tracked at a path the suite cannot
  delete. Its oracle re-review is out.
- THE FAMILY COMPARATOR still rides prod (the anchor fix's effect read at
  family level). Prod stays up until it finishes.

Also fully armed since the last section: the two P8 A/B boot configs (the
knob is the ONLY difference between the arms), the F5 arm configs with
their exact boot command simulated end-to-end, and the go/no-go readiness
script the window opener runs first (21 artifacts + 3 digests + prod
health; exits 0 only on all-green).

The window opens the moment the two oracle verdicts return APPROVED and
the comparator finishes - the order and every leg's exact shape are in the
consolidated window-order document.

## 2026-12-08 (night, cont.) - the anchor fix's first FAMILY-LEVEL read

The family comparator finished (read-only; its script and the full table are
committed). Grouping the measurement by conversation family sharpens the
effect verdict:

- The evening window holds only TWO families (34 continuations), so its
  42.13% whole-population re-read figure is a two-family mix - it was never
  an effect number, and the report below never treated it as one.
- THE CONTROL FAMILY (no anchor) is stable era over era: its gap sits inside
  its own pre-fix band. Era mix alone does not move the anchor - so any drop
  on the anchored family is attributable to the fix.
- THE ANCHORED FAMILY re-reads FEWER tokens than its same-shape pre-fix
  comparison (-5989 on the mean gap), with the expected by-design growth on
  long prompts (the gap grows with prompt size because every continuation
  reuses exactly the anchor pair) and ZERO below-gate rows.
- The verdict stays DIRECTIONAL (n=8, one conversation). The confirm venue is
  the next-day comparable-mix read, whose recipe (family-grouped,
  prompt-banded, matched-size comparison, with the confirm/refute conditions)
  is written into the committed table.

Bottom line unchanged, now with family-level support: the fix fires cleanly,
the anchored conversations re-read the smallest delta, and there is no
below-gate regression anywhere.

The comparator no longer rides prod. Only the two oracle verdicts remain out;
the window opens the moment both return APPROVED.

## 2026-12-08 (night, cont.) - a leg-voiding driver defect caught before the window

Final pre-window pass caught and fixed a readout defect that would have silently
voided every F5 S0-spine leg: the engine prints its end-of-run summary (window
sizes + the per-T cost table - exactly the F5 measurement) to STDOUT after QUIT,
but tools/quant_quality.py discarded it (p.wait() on an undrained pipe). Fix
landed and smoke-verified (fake engine through the real prompt path; all three
line classes captured into <out>/summary.txt): commit 3a046541ad. The
window-order doc now carries the F5 leg's exact invocation (distinct out dirs
per boot, or each boot's summary overwrites the last): ae27eb886c. The
readiness manifest re-verified READY after both doc edits.

State unchanged otherwise: only the two oracle re-reviews remain out; the
window opens the moment both return APPROVED.

## 2026-12-08 (night, cont.) - the B1+B2 oracle verdict: APPROVED

The B1+B2 registration-fix re-review returned APPROVED with no blockers. The
oracle re-verified every claim on disk itself: the per-test configure-time
skip (CMakeLists:3998-4017), the 166/167 count, the empty default restoring
the pre-regression path byte-for-byte (this box's 0,1 lives only in its own
cache - not a release-default change; opt-in per CONTRIBUTING), the guard's
coverage with live provenance (passed, 0 conflicts), the clean 3-file scope
at HEAD == fork/helper-ipc-diet == 00fb5e2b25, the negative proof, and both
fixer flags. Five non-blocking notes dispositioned and journaled; the
negative-proof script is committed as durable evidence. The lane is closed -
your promotion decision is the only remaining one.

Only ONE gate remains before the window may open: the diag_boot --set-arg
hardening oracle verdict.

## 2026-12-08 (midday) - the diag_boot oracle verdict: APPROVED - the window opens

The diag_boot --set-arg hardening re-review returned APPROVED with no
blockers: the value-check holes measured closed (accepts 0/96/1024; refuses
1025/08/001024/0x400/empty/+1), the collision class closed twice, the argv
proof fail-closed in all three failure modes, the --set-arg= form
injection-free, the test coverage honest (both failures pre-existing). The
four deviations were each judged correct - one of them fixes an error in the
oracle's own earlier proposed literal. Four advisory notes dispositioned
no-action and journaled.

With B1+B2 APPROVED, the comparator done, and this verdict, ALL THREE GATES
ARE CLEAR: the consolidated prod-down window is now opening per the
window-order doc - the readiness manifest is the first command, then the
legs in order, then prod restores through the anchor-armed launcher.
## 2026-12-08 (afternoon) - THE WINDOW RAN: W2 FIRED END-TO-END, THE VERDICT IS IN, PROD RESTORED

The consolidated window's machine legs are DONE. Everything below is journaled and pushed (commits ab2cb331fb, cb66892194, 442516da91, 6782925d69, b72e366a02 on fixer/castagna-p1-p5-20261202).

**W2 route-C, both arms, valid legs.** Arm A (anchor ON) and arm B (control, anchor OFF) each ran boot 1 -> a 58k-token prefill leg -> stop -> boot 2 (conversation cache preserved) -> a restart leg that must MOUNT the parked conversation from disk. Both arms' restart legs hit the same checkpoint on disk and mounted the SAME 58,418 tokens - the gate the runbook demands fired in both windows, and the same-length rule (mounted L == re-read L) passed in both.

**The verdict at the mount boundary (same 58,418 tokens, both arms).** The fields that hash the restored K/V state itself (pooled, kv, mtp, stale, pooled_full) are byte-identical across anchor ON/OFF. The five other fields that differ (gdn, ple, tail, dead, ple_prev) are NOT comparable state at all — the fingerprint line prints BEFORE the saved state is installed and the re-read instrument skips the install, so those fields showed leftover session memory (arm A's voided first attempt left residue; arm B was a fresh process). Both arms in fact mounted the same checkpoint WITH its pair. (Corrected per the oracle disposition in the section below; the original sentence here was overturned.) After generation, both arms' end states are byte-identical and BOTH arms' replies are byte-identical (same sha). Read plainly: the anchor does not change the mounted K/V state or the generated output; it only adds its own bookkeeping. Per the runbook's own rule ("divergence = a defect, escalated to the oracle before any default flip") the formal verdict line is divergent, so it went to the oracle: **the oracle disposition has landed** (see the next section — K/V parity confirmed, the divergent fields explained as non-comparable residue, the default flip stays blocked). A second, independent on-box verification lane also re-checked the raw evidence.

**Two request-builder defects were found and fixed before the valid restart leg** (both in the leg's request builder - NOT engine defects; the first attempt was voided by them and its artifacts are preserved): the saved leg-1 reply was loaded as a record dict instead of its text, and the body omitted the benchmark driver's parity fields, which made the server render the prompt at the wrong thinking-effort level - the prompt then diverged from the parked conversation at token 9 and the disk lookup refused it. With both fixed, the engine's disk-restore mechanism was proven live exactly as designed.

**The gdn_rec_head test's earlier failure is closed: environmental.** Re-run with prod down and RAM free: PASS (the loader guard + the test, exit 0). The 2026-12-07 failure was host-RAM malloc exhaustion, not a code defect; no change needed.

**Prod is restored and verified.** The champion pair came back through the sanctioned launcher: engine 6e2b48f4, helper 9d16742d, the anchor env armed (STRATA_GEN_ANCHOR=1, min 16384 tokens), the supervisor pair attached, and real completions verified through the server. The stale swift15 launcher trap was respected (never fired).

**Your decisions, now with the W2 evidence attached (none made by the agent):**
- The 2*lent reserve default flip (conv_cache.hpp:135): still double-gated - the W2 K/V parity is confirmed, the oracle disposition has landed (the flip stays blocked on the unmeasured running state and the +4.24% cost), and the flip is yours regardless. The prod-shaped cost measurement stands: +4.24% slower prefill, identity exact.
- P2b go/no-go: still blocked on your F5 re-plan (the pinned vehicle cannot produce the n4/n8 window numbers; salvage routes are journaled).
- The remaining operator list is unchanged: the anchor-fix verdict, M3 K-window, P4 close, the libamdhip64.so.7 link-flag cure, promotions (none made), the pin-binary incident, oracle dispositions.


## 2026-12-08 (afternoon, cont.) - the oracle verdict on W2: the anchor is CLEAN, the half-match is explained, the default flip stays blocked

The oracle re-verified every claim on disk and ruled: **the K/V parity result is confirmed** - at the same 58,418-token point, the anchor arm and the control arm stored byte-identical conversation bytes, produced byte-identical end states and byte-identical replies. The anchor changes nothing about what is saved or computed.

The five fields that did not match are explained and are NOT a defect: four are pre-install residue - the fingerprint line prints BEFORE the saved state is installed, and the re-read instrument (used in both arms, identically) skips the install, so those four fields showed leftover memory from whatever the engine did just before (arm A had a voided first attempt, journaled, that left residue; arm B's valid leg was the first request after its reboot). The fifth (ple_prev) is host bookkeeping and not a checkpoint field at all.

What the window therefore did NOT measure: the live in-memory state right after a restore (the instrument itself prevents it). If you want a W2 that can be formally closed, it needs one extra fingerprint line after the install (or one arm pair without the re-read instrument) and both arms' restart leg as the first request after a cold boot - a small harness change, **your call**.

The 2*lent default flip stays blocked on three independent grounds: the code's own "opt-in until the parity window passes" note, the unmeasured live state, and the measured +4.24% prefill cost. Nothing is broken; nothing was promoted; the anchor stays live and opt-in on prod exactly as you left it.
## 2026-12-08 (afternoon) - the speed measurements armed (SUPERSEDED - the results landed the same evening, see the next section)

You asked for speeds on three items - the 2*lent reserve, the P2b/F5 spec windows, and the P4 tiles. All three are now armed end-to-end, and every leg is PAUSED until you say go (you are using the computer; nothing boots or measures without your word).

**The firing vehicle is built and validated** (bench/fault-va/speed_window_20261208.sh, pushed and journaled): six arms, each a one-command boot-leg-stop-verdict sequence -
- **spec4 / spec8** (the P2b gate input): the real serving engine booted at draft-window width 4 and 8, generating a full 512-token answer on the 80k-token benchmark prompt, with the engine's own per-round trace switch recording every window round. This is exactly the measurement the old broken vehicle could never produce (it only ever ran width-1 windows).
- **lent2 / lent1** (the 2*lent A/B): the exact proven tps-leg shape that produced the +4.24% number, now as a same-build pair - the current default reserve (k=2) against a k=1 variant (BUILT and parent-verified: engine commit f237b1573d on helper-ipc-diet, pushed; the k coefficient is now a build-time option, default 2 keeps today's arithmetic exactly).
- **tile64 / tile32** (the P4 A/B): our current MMQ tile geometry against a J=32 variant (BUILT and parent-verified: engine commit f948c57b04, pushed; the J choice is now a build-time option with the default emitting no define, and the switch needs no patch to the vendored ggml tree - the J=32 row already exists upstream, output bitwise-same).
Both variant binaries passed the canonical link checks; all six arms are prep-validated. Each pair then needs one boot per arm on the same day, same protocol.

**What each leg feeds:** the n4/n8 trace numbers decide the P2b port go/no-go (its gate was never measurable before); the lent pair decides the 2*lent default (currently blocked on the closed parity record + your call, with the +4.24% cross-day reference); the tile pair decides whether P4 closes as "no speed left" or a tile switch is worth it.

**Quality gates restated:** every work item rides the oracle-approval loop (the harness review is in flight on the local model right now, per your cost directive), and no measurement fires before your explicit go.
## 2026-12-08 (evening) - the speed measurements are IN: all three answers, one window

The window ran your go: six legs, same day, same protocol (the oracle-approved runner, the 80k-token benchmark prompt, real 512-token generation, full memory trail on every leg, zero swap on every leg). One leg (spec 8) had to be measured twice - the engine died silently on the first try and the box was restarted; nothing from the dead run counts. Prod was restored through the armed launcher and verified with a real completion. The engine writes every decision in its own words; here are the results:

**1. Widening the draft window from 4 to 8 (the P2b question): a clear loss.**
At 80k tokens of context, width 4 generates 30.3 tokens/s (34.9 with a warm cache); width 8 generates 21.2 (24.2 warm) - about 30% slower. The reason is in the acceptance numbers: at width 4 the model accepts 58-69% of drafted tokens; at width 8 only 29-31%. The wider window drafts 2x more tokens per round and accepts fewer of them. Prefill speed is unchanged (507 vs 513 tokens/s). Your prod currently runs width 5 - untested today, but the direction of the curve says wider is worse on this engine.
**Your decision input: keep the current width; do not widen.**

**2. The 2*lent reserve (k=2 today) vs a 1*lent build: the smaller reserve is faster everywhere.**
Same-source builds differing only by the reserve coefficient: the 1*lent build prefills 2.5% faster (537.2 vs 524.0 tokens/s) and generates 9-11% faster (35.2/38.1 vs 32.3/34.2 tokens/s). The replies are byte-identical and acceptance is identical - the coefficient only changes memory budgeting, never the computation. This confirms, same-build, the earlier +4.24% cross-day reference: the 2*lent reserve costs speed.
**Your decision input: the 2*lent flip's speed case is now measured in its cleanest form. The parity record (closed, oracle-approved) proved the outputs identical; the speed cost is real. Whether the crash-survival headroom is worth ~9% generation speed is your call - that trade was the whole point of the reserve.**

**3. The MMQ tile geometry (P4): nothing to gain, closed.**
The J=32 tile variant is 1% slower at prefill and identical at generation, with byte-identical replies. The default geometry stays. P4 closes as "no speed left on this axis".

**Where the numbers live:** every leg's record, log and trace is committed (bench/fault-va/out/speed-window-20261208/ - records, logs, spec traces with per-round window rows). The per-round width traces (181 rows at width 4, 167 at width 8) are the raw evidence behind the acceptance numbers, if you ever want the round-by-round picture. The oracle review of the whole window (the numbers, the two engine commits that built the variants, the disk-write investigation) is running on the local model now; the journal carries every step.## 2026-12-08 (evening, cont.) - your between-turns question, settled with log evidence

You asked whether turns now properly proceed without re-reading what was already read. The settling measurement (deepseek lane, your call) read the production log region turn-by-turn and settled it:

**The answer is PARTIAL, and the cause is now precise.** The anchor machinery captures correctly - 142 anchors landed in the measured region - but the mount almost never uses them. Of 23 distinct reuse floors, only 2 ever sit on an anchor position, and 19 of the 23 sit on the old 16,384-token cadence the prompt path has always used (four floors are off that lattice, one of which - 31,293 - is the region's only unambiguous anchor mount). One log line says it outright: a checkpoint covering 194,740 tokens was mounted at token 10,519. The oracle re-review traced the decisive selector in the code: the mount's lookup (DiskCache::best, conversation_disk_cache.hpp:208-245) picks the deepest periodic checkpoint and - in its own comment - never consults the anchor values, so the 142 captures exist but are not selectable. That is the exact, bounded target for the fix you ordered. So the next turn re-reads whatever lies above the old-cadence floor - up to ~16k stale tokens - instead of resuming at the gen-end position the anchor recorded.

**Concretely, what this costs you per turn:** the re-read is compute (prefill over the stale tail). It does NOT cost extra writes: the per-turn disk writes come from the publish flag (idle-save), which fires on essentially every turn in the region - 167 writes over 174 requests, median 1.4-1.5 s, ~2 GiB per snapshot (the surviving snapshot files measure 1,974.7 MiB and up). Two turns in the region genuinely skipped their write (the below-4,096-tokens rule fired); the other 166 "skip" lines are duplicate bookkeeping attempts, not skipped turns. (Corrected per the oracle re-review: the counts are snapshots of a live log - the region keeps growing.)

**The two decisions this hands you:**
- The anchor-mount fix (make the mount prefer the newest gen-end anchor) is a bounded, concrete engine change that would make long conversations resume at the true frontier. It changes reads, not writes.
- Reducing the writes is a separate decision on the already-mapped knobs (park-gain up = fewer writes but staler restore points; idle-save off = no writes but no cross-boot continuation and no anchors). A fix that keeps crash coverage but cuts the write wall does not exist today - that would be new engine work.
Both reviews (this settling report, and the whole speed window) are with the oracle now; nothing is recommended or changed until they land and you decide.## 2026-12-08 (late evening) - correction: one conversation; the log counts every rider on prod

You noted you always only ever ran ONE conversation. That stands for what you ran. The measured region (the engine's request log) is the sum of ALL riders on prod in that window - and agent/subagent sessions ride prod by the standing rule, each being a separate engine conversation with its own growing prompt. The log shows it: prompt lengths repeatedly drop back to ~13-16k and regrow (one conversation's prompt only grows), multiple distinct base prefixes, and the streams interleave in time. So the "switch case" is not hypothetical user behavior - it is the normal load on this box (your conversation + agent turns interleaved).

CORRECTION (your second note): you state there has always been exactly ONE session, managed carefully. That ground truth stands; the earlier "agent riders" attribution in this section was inference the log cannot prove (request lines carry no session ids). Under one session, the log's shrink-and-regrow pattern has two possible causes: subagent turns your one session spawns (each a separate engine-level conversation), or client-side compaction (a summary replaces history, the prompt shrinks, then regrows). Which one it is decides what the anchor-mount fix buys: switch-driven remounts are exactly its target; compaction-driven remounts it cannot help (anchors serve continuation, not rewrite). A read-only correlation investigation (log timestamps vs the opencode session DB) is running to settle it; its verdict lands before any restatement of the fix's value. The 60k publish interval remains the primary per-turn win regardless - the write fires at every request boundary. Both changes remain ordered and in flight.## 2026-12-08 (night) - the attribution verdict: the one-session picture confirmed; the fix's value quantified

The correlation investigation (log timestamps x the session database, row-matched not grouped) settled the earlier dispute: the region is ONE session tree - five subagent sessions, all children of one parent (the parent runs on the remote model and never touches prod). Zero compactions anywhere; every prompt shrink is a new subagent's first prompt. The bases decode - stated as an inference from the perfect agent-to-base correlation, not a measured prompt length: 10,519 = the explorer system prompt, 10,797 = the oracle system prompt; the 16,384 ladder is the prompt-cache checkpoint spacing.

ONE MISMATCH with "exactly one at a time, including subagents", now CLOSED by the review: from 09:39 to 10:58, three subagents (an explorer and two oracles) were genuinely live at once - 58 overlapping request pairs among 37 requests; the parent's dispatch timestamps prove concurrent child turns (fire-and-forget dispatches with the parent polling mid-flight), not overlapping dispatch of finished work. The one-subagent-at-a-time rule was broken in that window by the earlier parent session - which is precisely what produced the heavy switch traffic the fix targets.

THE VALUE LEDGER (the anchor-mount fix's measured case, corrected per the oracle review): re-read total 1,020,870 of 3,386,631 prompt tokens (30.14%); continuation re-read to the previous generation end - the fix's addressable share - 844,200 tokens over 83/83 continuations (the earlier 718,206 figure reached only the previous prompt end, understating by the 125,994 tokens of previous outputs; full decomposition: continuation reads 954,127 = 844,200 avoidable + 109,927 genuinely new); session-start re-read 66,743 (not fix-addressable - a first request has no prior prefix; cross-session prefix sharing does not happen for NEW conversations, while conv-137's resumptions show the anchor/checkpoint path does fire when an existing conversation resumes); TWO whole-prompt re-read events, not one. The 107,834-token chain lost at 10:00:05 while two oracles held the slots (fix-addressable). And conv-110 re-read its whole 21,153-token prompt - the actual mechanism, per the review: the request's prompt sat 15 tokens BELOW its published 21,168 checkpoint (the pair's deeper boundary was 21,148), so no legal mount existed (the lookup refuses a "checkpoint" covering the whole prompt); its 21,168-token park had streamed normally, and the "checkpoint is not a live token prefix" line is the snapshot RE-PARK refusal, which recurs on hundreds of log lines and is not this request's cause. Whether an anchor mount could have served it depends on whether its first 21,148 tokens matched - the log does not establish that, so it is a whole-prompt re-read of UNPROVEN anchor-addressability, not a confirmed second fix-addressable loss. Reconciliation: line 256 of this report identifies the same request as a deliberate 21,153-token probe from the earlier anchor-verification lane - it was not an organic conversation loss. Also corrected: the three-concurrent-children window is 58 overlapping request PAIRS among 37 requests; the "day's compactions" count is 20 rows (all on surplus-provider sessions, none on prod).

The 60k gate remains the write-side win. Remaining gates before the apply window: the fixer's build + parent verification, the fix's oracle review, and the attribution report's oracle review.## 2026-12-08 (night, cont.) - what a turn costs today, and what changes

You asked what exactly the cost between turns is now, and whether we park/unpark after every turn. Measured answer: you are NOT unparking every turn - only actual switch-backs restore. But you ARE writing on essentially every advancing turn:

| Case | What fires | Measured cost |
|---|---|---|
| Same conversation, no other rider | No park/unpark - live K/V reused (80,322 reused + 18 read, the speed legs). Only the idle-save write, any turn advancing >=4,096 tokens | ~1.4-1.5 s median, max 4.1 s, ~2 GiB per snapshot - fired on 167 of 174 requests in the region |
| Switch-back (your regular case) | The write, plus a disk restore, plus the re-read tail above the 16,384-token floor | Restore SCALES with conversation size: 12.2-13.7 s at 58k tokens (W2, measured), 20.8-21.6 s at 144k tokens (prod log, measured), ~35-40 s at the full 262k context (extrapolated, not measured); re-read tail 844,200 tokens to the generation end over 83 continuations (avg ~10.2k tokens, ~20 s at ~513 tok/s prefill; the fix's addressable share) |

The no-RAM path you asked for is exactly the two changes in flight: the 60k publish gate removes the per-turn write (writes fire once per ~60k tokens of advance - most turns then pay zero write wait and near-zero disk churn), and the anchor-mount fix removes the re-read tail on switch-backs (mount at the newest published anchor). The RAM tier moves to 2048 MiB per your later decision (it rides the same apply window), so switch-backs of conversations up to ~80k tokens restore from RAM instead of the disk wall; and the partial-restore feature you then ordered (the RAM tier holds the head that fits; the restore composes RAM + disk) extends that to oversized conversations - its implementation is queued behind the castagna plan.

## 2026-12-08 (night, cont.) - two mechanics you probed, answered

Does the 60k gate reduce the TOTAL bytes written over a conversation, not just the write count? Yes - each publish writes a whole snapshot (the tier has no delta writes), so total bytes = publishes x snapshot size. A 13k->80k conversation: ~16-17 whole-snapshot writes today (~15-20 GiB total) vs 2 writes at the 60k gate (~2-3 GiB) - roughly a 10x cut per long conversation. The remaining writes are still whole snapshots: bigger, rarer, same coverage per published copy.

If a conversation outgrows the RAM tier, does its first 2048 MiB still come from RAM? No - the RAM tier is all-or-nothing per parked snapshot: a snapshot exceeding the ceiling is never built in RAM at all (that park goes straight to disk). While a conversation fits (<~80k tokens at 2048 MiB), its unparks restore from RAM; once it outgrows, every later park is disk-only and every later unpark restores the whole snapshot from disk. The measured 113k-token conversation would live on disk its whole outgrown life even at 2048. (Whether a stale-but-fitting RAM copy could serve as a mount source for an outgrown conversation is not established on the record; checkable in code if that case matters.)## 2026-12-08 (night, cont.) - the RAM-tier decision trail

You declined the 6144 MiB raise (park/unpark was fallback-only at that point; and separately, you said you don't want to spend more RAM on this), then probed whether 2048 MiB would help and whether it would reduce disk writing. The answers on the measured record: 2048 MiB (~80k tokens) would buy only the unpark medium - switch-backs restore from RAM instead of the ~13.7 s measured disk restore, for conversations up to ~80k tokens (4 of the 5 measured conversations fit; the 113k outlier stays disk). It does NOT reduce disk writing: the per-boundary writes are the idle-save publish, gated by park-gain, regardless of where the parked copy lives - the write reduction is the 60k gate's job (already armed; ~10x total-bytes cut per long conversation). THE DECISION STAYS OPEN - the full ladder on the measured scaling (~40 tokens per MiB): 512 (unpark keeps the ~13.7 s disk-restore wall on every switch-back) vs 2048 (RAM unpark up to ~80k tokens: 4 of the 5 measured conversations; 2 GiB) vs 4096 (RAM unpark up to ~160k tokens: ALL five measured conversations including the 113.9k outlier that dominates the re-read ledger; two mid-size interleaved conversations also co-reside; 4 GiB). None of these reduce disk writing - that is the 60k gate's job - and the RAM tier stays all-or-nothing per snapshot. It rides the same one-restart apply window; if included, the RAM-restore wall gets measured in the apply-window verification.## 2026-12-09 (early hours) - the speed chapter closed: the flip called, lent1 marked

You asked when the speed results land. The chapter was already measured and oracle-approved; you then called the one open item: the 2*lent k=1 flip is IN, boarding the same build as the anchor-mount fix (one binary, both changes - the define rides the fixer's current build; the combined sha is recorded at parent verification). And lent1 (the k=1-compiled engine) is MARKED FOR PROMOTION to champion/prod as you ordered: on a PASS apply-window verification the promotion executes as pre-decided; on any FAIL the finding returns to you before anything is called champion. The window does not re-measure the speed arms - k=1's gains are the frozen record (+2.5% prefill, +9/+11.4% TG over the k=2 default, byte-identical temp-0 replies); the window verifies the combined binary's behavior live (anchor mounts, write cadence, the RAM tier, the k=1 configure-line check). The remaining closed defaults: spec width 4 stays (n8 loses 30-31% TG), MMQ tile J=64 stays (J=32 is a 1% prefill loss).## 2026-12-09 (early hours) - the conv-cache design brief landed: what 2048 + partial restore actually buys

The read-only design lane delivered; the brief is filed in full (bench/fault-va/out/partial_ram_restore_for_conversation_cache-plan-20261208.md). Its oracle review rounds 1-3 landed: the core design confirmed (the restore half exists and is tested in prod; the park half is the missing piece); round 2 caught one real correctness bug (the tail write must keep its unchanged offset - the earlier form would shift the tail and corrupt the pool) and qualified the payoff by density (below); round 3's four items (the H-below-U case deleted - the composite takes any H < T; the 65,536 head qualified to 36.8 density; a stale lattice rationale; table rendering) are applied; round 4 (2026-12-09): APPROVED - the review is CLOSED. The design is accepted; the implementation is parked behind castagna and its one open measurement gate (the validate/transfer pass split) is taken in its apply window. The numbers below are the corrected ones.



The decisive finding: the RESTORE half of partial restore already exists, is tested, and runs in prod today (the neighbor-borrow path uses it); the missing half is the PARK side - today's ceiling is a boolean gate, not a budget. So the feature is "build a shorter image at park, then compose with the disk mount," not new invention.

The payoff at your decided 2048 MiB:

| Conversation | Image size | What 2048 alone does | What partial restore adds |
|---|---|---|---|
| 29k / 44.7k / 46.2k / 68.4k tokens | 725-1,710 MiB | fits whole - RAM-speed restore (~1.3-1.5 s) | nothing needed |
| 113.9k tokens (the outlier) | ~2,848 MiB | disk only today: 16.5-22 s | density-qualified, MODELED: 34-37% off the wall at the measured 31.7 tok/MiB (head 49,152 tokens - the 65,536 head is 19 MiB over budget there), 45-50% at 36.8, ~55-62% at 40 |



Two honest caveats. First, 2048 is the whole tier's ceiling, so interleaved conversations divide it: parent + one subagent means a realistic ~1 GiB head (~36% of that outlier's restore); four resident conversations quarter it (~18%). A 228,966-token park is on the record, so conversations past ~80k are routine - the broader value is the wall stops being "conversation size decides everything." Second, one open measurement gates the biggest share of the win: the observed wall is disk read + checksum (~110 MiB/s), not the copy into VRAM. The disk read is two passes (checksum pass, then transfer pass): skipping the below-head bytes in the transfer pass is contract-free, but skipping them in the checksum pass - where the disk time lives if it dominates - breaks the file's global payload hash and needs a real contract decision (a "verified extent" or per-range checksums); the plan measures the pass split BEFORE choosing (a gate step, not an assumption).

Status: the brief's oracle review is in flight; the implementation stays parked until the castagna plan completes, per your sequencing. After castagna: the fixer implements the 10-step plan in the same worktree, then a later apply window measures the real walls.
## 2026-12-09 (evening) - THE BATTERY PASSED, THE PRE-MARKED PROMOTION IS EXECUTED

Your 2026-12-09 pre-decision ("already mark lent1 for promotion to champion/prod") fired exactly as pre-decided: the apply-window verification battery finished, every behavioral gate passed, and the lent1 tuple is now the champion, serving prod at this moment.

The battery (bench/fault-va/out/apply-window-20261209-battery/, ~22 min, three legs: A ~145k/206k tokens, B 24.6k, C 2.4k):

| Gate | Question | Verdict | Decisive evidence |
|---|---|---|---|
| 5a | the 60k park-gain write gate is live | PASS | skips "advanced 25/52/30/35/36 of 60000"; park1 145462 -> park2 206447 (60985 advance); zero boundary writes |
| 5b | continuations mount at deep published pairs | PASS | mounts at 145330/145857/24534-of-24667, never the 16384 lattice floor |
| 5c | displaced long conversation restores from disk at its own anchor | PASS | A4 restored 206315 tokens from disk in 27998.6 ms, mounting at its own newest pair |
| 5d | anchor-less restores keep the old rule | PASS | C restored at full pair 2368 |
| 5e | RAM ceiling + RAM park hold | PASS | 2048 MiB ceiling holds; RAM park proven ("parked 2536 tokens in 208.1 ms; parked=1") |
| 5f | identity/k=1 live | PASS (pre-verified) | engine sha 76fdc2f4, park-gain 60000 + ram-mib 2048 cmdline, cold-fill arithmetic cap 14.86 == filled 14.86 GiB |

The fix's own oracle review returned APPROVED in parallel (the p>=n residual closed: the anchor mounts in both prompt shapes; no regression).

The promotion (commit 8ecde5d9 + the comment trim ad12260, both pushed):
- Engine 76fdc2f4 (ONE binary: the anchor-mount fix + STRATA_COLD_FILL_LEND_K=1), pin run/candidate-pin-20261209-anchorfix-k1; helper 9d16742d (byte-identical copy).
- Config prod-config-20261208-park-gain-60000-ram-2048-armed.json: park-gain 4096->60000, conversation-ram-mib 512->2048, exe -> the pin engine; env STRATA_GEN_ANCHOR=1 + MIN_TOKENS 16384.
- CHAMPION.md new top section + CHAMPION.json repointed; the standing launcher's BIN/CONFIG defaults repointed (the 2026-12-03 lesson applied: bare boots must land on the promotion, not silently revert).
- The live pair was NOT restarted (it already serves the promoted tuple through the sha-guarded armed launcher; identity verified at boot).
- Rollback, one boot to the 2026-12-01 ports champion: stop-prod.sh then the env triple (absolute paths) - recorded verbatim in CHAMPION.md.
- k=1's speed carries on the frozen oracle-approved record (+2.5% prefill, +9/+11.4% TG, byte-identical temp-0 replies); not re-measured this window, per the plan.

Two honest measurement gaps, both flagged to the partial_ram_restore lane (the next work), neither a failure:
1. The from-RAM restore wall was not exercised this window (no RAM-parked conversation got evicted from the live KV pool; the old champion's 198.5 ms at 6646 tokens stands on record).
2. The 24.6k-token leg parked disk-only, vs the plan's <=~80k-to-RAM expectation - the bytes field implies ~124 KiB/token vs the old champion's ~15 KiB/token (discrepancy unresolved; the parked plan measures it).

A post-promotion soak is riding prod now (swift-1.5, the only model allowed there), verifying sustained serving on the promoted tuple; its report lands when it finishes.


## 2026-12-09 speed compare: new champion vs previous prod (operator-ordered window)

Window: 4 interleaved COLD cycles (prev, champ, prev, champ) 22:19-22:37 on :8009; identical tps2lent-pp80k config (bootcfg diff = engine exe + paths only); helper 9d16742d both arms; corpus e0f53e97.

| Judge metric (like-phase) | prev prod 6e2b48f4 | champ 76fdc2f4 | delta |
|---|---|---|---|
| Cold 80k prefill (tok/s) | 530.7 / 530.1 | 532.6 / 531.6 | +0.3% |
| TG, 257 tokens (tok/s) | 32.3 / 32.2 | 32.2 / 32.1 | ~0% |
| Warm-mount wall (s) | 22.9 / 23.0 | 23.5 / 22.6 | ~0% |
| max_rss (MiB) | 37062-37078 | 35766-37074 | parity |
| max_swap (MiB) | 1756-1762 | 1756-1759 | parity |

Verdict: AT PAR - the promotion costs no speed. Temp-0 gate PASSED: all 8 legs byte-identical, including cross-arm (cold replies 3a34f9597250, warm 3da8d0392874).

Reading: the 12-08 frozen record's +2.5% PP / +9% TG was k=1 vs k=2 on the same-source pair, same day - NOT new-prod vs old-prod. Tonight's full-lineage compare shows both binaries boot with the identical warm VRAM state (cold fill 14.86 GiB each: the Dec-1 champion predates the 2x-lent-reserve commit, the k=1 flip removes it), so identical speed is the expected result. lent1's 35.2 TG was the same binary bytes + same config measured on 12-08; tonight both arms measured ~32.2 with identical draft acceptance (161 of 243) - day/boot-state drift, which is why the regime only compares same-day pairs. The promotion's wins are the anchor-mount fix (deep conversations restore at the newest pair instead of re-prefilling ~190k tokens), the conversation-cache config, and byte-identical outputs - no regression.

Prod restored via the trap at 22:42 (engine 76fdc2f4, park-gain 60000, health ok, verified). The 22:42 PROD NEVER CAME UP line was a prod_up grep bug (head -c 12 cut the ok off the health body); fixed in the fire script.


## 2026-12-09 post-promotion soak: PASS

The soak rider (paused mid-run for the speed window, resumed after prod restore) completed its final report: 14/14 completion legs clean (A1-A5/B1-B5/F1-F4, 0 non-200 responses, growing conversations to 1030/825 prompt tokens, finish reasons all length except one stop). Batches 1-4 rode the pre-window engine pid 276221, batch 5 the restored engine 4021143 - identity re-verified on resume (engine sha 76fdc2f4, helper 9d16742d, park-gain 60000); conversation continuity is client-side history, so the restart does not invalidate the legs.

Elog fault watch from the soak baseline: 194,370 bytes / 791 lines of logs/engine-prod-champion-20261129.log (NUL-stripped) - zero genuine faults (no error/fail/abort/watchdog-kill/assert/segv/panic/corrupt; disk tier corrupt=0; every serve line timeouts=0 fallbacks=0). Only the two standing low-VRAM warnings (282/362 MiB, present on every boot since 2026-11-29 including pre-promotion boots - not a restoration defect).

Anomalies, all classified and non-prod-affecting: F4 is absent from the runner's state bookkeeping (the request itself returned 200 - client-side only); one external 19-token continuation probe from another client rode :8009 during the final batch (noted for window-confound hygiene); the client-vs-engine token accounting convention differs (all finishes correct).

With this, the promotion evidence set is complete: battery PASS (5a-5f), promotion landed, speed compare AT PAR with byte-identical outputs, soak PASS fault-free. The promoted tuple (engine 76fdc2f4 + park-gain 60000 + RAM tier 2048 + gen-anchor) is serving on :8009 and is the standing production configuration.

Records: run/soak-anchorfix-k1-20261209-{notes.txt,state.json,prompts.json,runner.mjs}; journal entry + records pushed at 8ee54bd.


## 2026-12-08 correction: the "35 -> 32" changepoint does NOT exist (oracle audit, NOT APPROVED verdict on the first analysis)

The paragraph above that attributes the missing 35.2 tok/s to "day/boot-state drift (swap residue)" is SUPERSEDED. Re-verified from disk by an oracle audit (all citations reproduce; no fabrication):

1. No step happened between 17:36 and 22:23. The 35.2 leg (17:36) is ONE outlier at 76.00 ms/window, bracketed by 32-class legs five minutes either side: 17:31 = 32.3 (83.01 ms/win), 17:41 = 32.1 (83.34), 17:46 = 32.4 (82.57). Today's legs sit ~32.1-32.4 ALL day - tonight did not fall from 35, it WAS 32.
2. Swap is REFUTED as the cause: max_swap_used_mib = 0 on both the 35.2 leg AND the bracketing 32.x legs; Dec 6 measured 41.2 tok/s at swap 4180 MiB. Swap 0 already produces both classes.
3. The real, confirmed degradation is older and binary-independent: the 41-class (Dec 5-6: 3.10 tokens/window, 174/212 accepted, ~75-77 ms/window) vs the 32-class (today: 2.68 tokens/window, 161/243, 82.6-83.4 ms/window). The SAME binary 6e2b48f4 measured 41.2 on Dec 5 and 32.3 today. All four today's engine shas (6e2b48f4, 76fdc2f4, 643e8ef1, af6bb8a0) land in one population - the promotion is NOT implicated; the AT PAR verdict stands (the speed-compare table above compares two same-day, same-population legs; its temp-0 byte-identity gate stands).
4. Two terms moved between epochs: draft ACCEPTANCE 3.10 -> 2.68 tokens/window (rate 82.1% -> 66.3%) - the solid one - and per-window host cost ~75-77 -> ~83 ms, which is NOT resolvable: ms/window drifts 76.5 -> 131.7 within a single Dec 6 boot at identical work (72% spread).
5. BUG SIGNAL per the operator's temp-0 rule: identical prompt + temp 0 produced response sha ad834eb0 (Dec 5/6) vs 3a34f959 (every Dec 7 leg). Reproducibility holds WITHIN a box-state epoch and fails ACROSS epochs - investigation dispatched (read-only, surplus); per the standing rule this is investigated before any speed remeasurement.
6. The proposed "swap 0 vs induced swap" A/A is cancelled - not decisive (swap=0 yields both outcomes; leaves the -13.5% acceptance term uncontrolled). Replacement candidate (operator decision, needs a prod-down window): N>=6 identical pp80k legs in ONE boot to measure the ms/window drift band + a same-boot interleave 6e2b48f4 vs 76fdc2f4 to settle the binary question.
7. Housekeeping: folder names lie - speed-window-20261208 and speed-compare-20261209 BOTH ran local 2026-12-07 (epochs 17:31-17:46 and 22:19-22:37). Journal epochs: see JOURNAL-live-racedraw-20261204.md entries df4a891 (first analysis, superseded) and cb5877d (audit correction, authoritative).

## 2026-12-08 closeouts: fixer cache-work loop APPROVED; disk cleanup done

**Fixer partial-RAM-cache loop CLOSED - APPROVED (oracle round 4).** After three fixer rounds the code passed; the final blocker (E1, "the test binary was stale") turned out to be a MISDIAGNOSIS by the reviewing oracle itself - reproduced from build: at -O3 the pre- and post-fix test sources compile byte-identical, so the matching md5 was expected; the assertions were always live (forcing a predicate false fails the test). The fixer's counter-analysis was right, and the fix it made (asm barrier so pass-labels survive the optimizer) stays as an evidence-hygiene improvement. Worth noting for trust calibration: the agent that raised E1 also ran the adjudication and openly retracted; the reproduction (compile both revisions, compare) is the durable lesson. One record defect remains and is annotated in the journal (a commit subject contradicting its own body) - not worth rewriting pushed history.

**/mnt cleanup (operator order): freed 6.4 GiB, 99% to 98% full (23G now free).** Only pre-Dec-06 conversation caches removed; nothing younger than 48h, no evidence, pins, helpers, or the live window touched. Full table: run/mnt_cache_cleanup_report_20261208.txt. FLAGGED for your decision: seam-isolation-20261130/ 4.1G of old logs+samples (retiring a whole window is your call); the ~48G in run/ becomes collectable ~48h after the current windows close.

**Open decisions (all need you, none block the in-flight work):** (1) GPU validation window timing - run conversation_snapshot_test + _ckpt_async (CUDA build) + _vram_slots to exercise the approved B1/B2 code at runtime; needs prod down, delegated to a subagent, your slot. (2) The fill-mib harness fix (scripts hardcode 7000; prod uses 7500 - the epoch cause) queues to the fixer the moment the repeatability window lands, since it edits those very scripts. (3) seam-isolation 4.1G retirement (yes/no).
## 2026-12-08 CORRECTION: the fill-mib epoch-cause claim is REFUTED by its own decisive test

The Dec-08 sections above recorded the harness fill-mib drift (7000 vs prod 7500) as the cause of the Dec-07 speed epoch (41 to 32 tok/s). The operator-signed two-boot decisive test ran tonight (same engine 6e2b48f4, same config, same prompt; only the helper fill cap differed): fill 7500 **does** restore the 3934 expert rows and the ~76 ms/window cost of the 41-class, but acceptance stays at modern levels (155 of 237, not 174 of 212) and the temp-0 output is a **new third sha** - the old ad834eb0 did not come back anywhere today. **Fill drift is real and the harness fix stands (oracle-approved), but it is NOT the epoch cause. The 41-to-32 cause is still open**; a read-only round-2 hunt is running over the existing logs (no remeasurement, per your temp-0 rule).

**Repeatability window results (the numbers you signed off):** binary question holds **AT PAR** on the only fully-clean paired cell (p9: prev +1.00% PP, +0.62% gen; both 161/243, same sha). The single-boot drift-band legs (phase 1) were **contaminated by this parent session's own model calls hitting :8009** (foreign 80k-token passes); they measured noise, not the regime band - the band stays unmeasured until a run with the parent fully silent. Lesson recorded: after dispatching a prod-window runner, the parent must emit nothing until the runner reports. Prod is back on the promoted champion, verified with a real completion.
## Audited window update (oracle re-verified every number from records/elogs, Dec-08 ~04:00)

**The runner's phase-1 "band" numbers were fake data** - the band analyzer grabbed the contaminating passes' judge lines instead of each leg's own (bug found; fix dispatched). Real contaminated legs: 19.3-29.3 tok/s - contamination hurts decode itself, which is exactly why the band run must have the engine **fully idle** (no parent turns). Audited clean set (5 cold legs): **gen 32.3-32.7 tok/s (1.2%), wall 165.3-171.7 s** - binary parity **confirmed but weak**: resolved only to ~±2%, and the single-boot drift band is still unmeasured. Fill-check numbers confirmed, one decisive refinement: at fill 7500 tonight the 3080 layout is **identical to Dec-05** (3934 experts, 67 MiB free after fill, ~76.6 ms/window) **and the output is still a third sha class** - the 41->32 epoch cause is **not** expert placement; the read-only hunt continues over the existing logs. All harness fill-mib stragglers are now fixed in git (every window script reads STRATA_PROD_HELPER_FILL_MIB, prod parity; fv_boot.sh cache-wipe guard added - the probe showed its old jq fallback could rm -rf a wrong path).
## Epoch hunt answer (Dec-08 ~05:15, pending oracle full-chain audit): the boundary was a REBOOT

The read-only hunt found why the fill test failed to resurrect the old signature: the box **rebooted Dec-07 16:31->17:17** and the kernel changed (7.3.7 -> 7.3.8). The 41-tok/s signature (`ad834eb0`, acceptance 0.821) appears in **every** leg only **before** the reboot; every leg after is a modern class (fill then picks which one). The 11:41 leg I earlier called the first new-class leg was in fact a **third** signature (`ae746892`) from a different test arm - corrected in the journal. Two candidates remain for what the reboot changed: **(1) kernel/box itself** - the only persistent box-level difference (definitive test needs booting 7.3.7 = your reboot decision), or **(2) our harness protocol** - the old 41-class legs were the **first request** on a fresh boot; since then every harness leg runs warm-up requests first, which drops draft acceptance (fresh 0.821 vs ring-restored 0.76-0.78 vs cold-mount 0.65-0.66), and the engine's own route-tail-skip setting (on since always) lets acceptance shift which experts are skipped and thereby the temp-0 answer. **Either ending is benign for your speed question**: either the box changed under us at the reboot, or the "41" was a pristine-drafter measurement artifact (and the venue has been at current numbers all along) - in **neither** case is the promoted binary slower (audited AT PAR). The cheap test (no reboot, ~15 min, prod-down, **parent session silent**): one boot, cache wiped, the 80066 corpus leg as the **first** request at fill 7500 on the prev binary - if `ad834eb0` returns, it is the protocol, closed; if not, the kernel question is yours to decide (reboot into 7.3.7, run the same leg). The window script is armed and verified; **your word to fire**.
## Audit correction to the epoch answer (Dec-08 ~06:05): two mechanism claims DEAD; one clean decider left

The oracle full-chain audit of the epoch-hunt answer refuted two of its load-bearing claims: the route-tail-skip mechanism (that skip path is **inert** - its env switch was never set in either epoch), and the drafter mount-state story (restored-ring vs cold-mount boots give **byte-identical** results). What survived and what is new: the acceptance class tracks **what ran earlier in the same boot** - 0.82 on a first-request leg (only ever measured pre-reboot), 0.76-0.78 after a big 80k prefill preceded it (tonight's contaminated legs), 0.65-0.66 after warm-up only - mechanism unknown; the reboot/kernel change remains a weakened candidate. The single clean missing cell: **a pp80k leg as the boot's very FIRST request on the current kernel** (fill 7500). That window is now ARMED and audited-clean in git (d7f6bc55): boot, wipe, one leg, prev then champ, prod auto-restore, ~15 min, parent silent. **Your word to fire decides the next step: ad834eb0 returns -> epoch is boot-traffic state, no real loss; it does not -> exact Dec-5 replay, then the reboot-to-7.3.7 decision moves to you.**
## FINAL AUDITED ANSWER (Dec-08 ~09:45, oracle round 3, run/epoch3-audit-20261208/AUDIT-round3.md)

**Question: did the promotion lose decode speed? No — and now proven two ways.**

| Result | Evidence |
|---|---|
| **The old "41" output signature is back on the current box, on BOTH binaries** | A pristine window (boot, wipe, corpus leg as the boot's FIRST request, fill 7500, kernel 7.3.8) produced the exact Dec-5 signature (full sha `ad834eb0…60db`, acceptance 174/212) on prev AND promoted binary |
| **What actually changed on Dec 7** | **Nothing in the engine.** The signature class tracks request order: first-request legs land at 0.82 acceptance; ANY earlier request in the same boot (even a tiny warm-up) moves it to 0.65-0.78 and to the other output class. Correlation is exact; mechanism not measured. Kernel/reboot hypothesis: dead |
| **Promotion numerics** | The two binaries produced a **byte-identical delivered temp-0 completion** (full 64-hex match) on this corpus and protocol (one pair per arm). The promotion did not change outputs |
| **Promotion speed** | **AT PAR ±2%** (earlier 4-cycle ledger), unchanged; tonight's single pair (+4.1% gen for promoted) is n=1, not a claim |
| **Still open, and NOT an engine matter** | The same binary that did 41.2 tok/s on Dec 5 does 36.8 in the identical output class tonight (~11% slower per window). This is box state (page-cache/swap/what-not since the Dec-7 reboot), not code. Optional follow-up: hunt it with a pristine re-run in a cleaner box state (~15 min prod-down window) |
| **Step-7 GPU validation (fixer chain)** | **GATE FAILED:** all three CUDA snapshot ctests assert-fail identically ("head-restored K/V equals the whole restore's prefix"), ~0.4 s fast fail. Static diagnosis running; a ~3 min ctest re-run micro-window needs your sign-off after the fix |

**State:** prod healthy on the promoted champion (pid 2418848). All harness/records/journal on fork.
## Step-7 status update (Dec-08 ~12:00, supersedes the step-7 row above)

The three CUDA snapshot-test failures were a **test-side defect** (the assert compared a restore against a baseline that skipped a rewind the restore legitimately performs - no engine bug; static diagnosis + independent oracle review both confirmed). Fix = test-only, two commits (`8d788e6454` correct baseline, `a30bf1bede` comments + a guard so the check can never silently degrade); compiled clean, oracle verdict **SAFE TO FIRE**. The re-run window is **armed**: `bench/fault-va/fire_cuda_ctest_micro_window_20261208.sh` - **~2-3 min prod-down**, md5-gates the fixed binary *before* prod is touched (a gate miss never stops prod), runs the three ctests while the 3080 is free, restores prod via the standard launcher with health verify. **One word from you fires it.**## Hunt verdict + the two windows now armed (Dec-08 ~15:00, post-GO)

**Your "hunt it" question - answered: the box-state speed cost is NOT the page cache.** The hunt window finished before your reboot (verdict at 13:08:14; the reboot only clipped the prod-restore tail; every number below re-read from records/elogs):

| Leg | ms/window | gen tok/s | output class | cache freed at clean |
|---|---|---|---|---|
| A control (box as-is) | **81.64** | 37.9 | ad834eb0 OK, 174/212 | - |
| B cleaned (cache-drop) | **83.04** | 37.3 | ad834eb0 OK, 174/212 | 858 MiB really evicted |
| Dec-5 target (same class) | 75.2-76.6 | 41.1-41.2 | ad834eb0 | - |

**Verdict: NOT-RECOVERED.** Cleaning the cache provably happened, and B was 1.7 % *slower* - the page-cache theory is **dead as the tested lever**. Prod identity after your reboot was confirmed read-only from /proc + sha256: the **promoted champion** is serving (engine 76fdc2f4f5ba + park-gain 60000, helper 9d16742d5f30, launcher verified from the live process).

**Where the ~6.5 ms/window shift lives (static analysis, parent-verified against logs):** the printed **GPU-reach wait is FLAT** (~20.1 Dec-5 vs 19.8-20.1 tonight) - and it is only **stage 0** of the 30/18 layer split. The whole shift sits in a **~35 ms/window block of verify that no counter prints** (Dec-5: 29.3, tonight: ~35.5). Leading hypothesis: **stage 1's own GPU wait (layers 30-47 + head), invisible to the current timing line**.

**Window now being armed (your GO): GPU stage-profile window** - one boot of the promoted champion with **STRATA_VERIFY_PROFILE=1** (a built-in per-stage profile the launcher already passes through), pp80k corpus as the boot's FIRST request (same Dec-5 protocol, so this leg **also replays the Dec-5 class question**), output class gate as usual, per-leg memory kept. It prints stage 0 vs stage 1 times and closes the 35 ms arithmetic empirically. **If stage 1 dominates, the cheap follow-up is a split rebalance (currently 30/18), not a kernel port.** Authoring now; I verify the script on disk, then a fire-runner runs it (~10 min prod-down, parent silent throughout).

**CUDA snapshot tests (step-7): the second failing assert is an ENGINE accounting hole - oracle APPROVED the fix.** The engine's cache-size ESTIMATE omits a fixed 40-byte term the actual saved image always counts; when a save reuses an unchanged prefix of the same size, the check fails by exactly those 40 bytes. Consequence measured statically: a park the estimate admits can be refused later (wasted work) and a <=40-byte ceiling overshoot - **no corruption**. Fix = one line (add the term where the estimate is built). Before touching the engine, a **falsifier** runs first: an existing host-only test (`conversation_validation_test`, CPU-only, never built here) already asserts estimate == actual - it is predicted to fail by 40B; if it passes instead, the diagnosis is wrong and nothing gets changed. After the fix + falsifier green, the ctest micro-window (~2-3 min prod-down) re-runs, and the 47 checks after this one - never yet executed - get their first run. Expect possibly one more excavation round.## PHASE-B final: ctest closed, what the 11% really is, and two decisions for you (Dec-08 ~16:45, oracle-audited)

**ctest (step-7 GPU gate): CLOSED.** All three CUDA snapshot tests pass on the fixed binary (device execution proven, not skipped) - the 40-byte estimate bug is dead in the code. **But the promoted prod engine predates the fix** (built Dec-07 20:34, fix landed Dec-08 14:27): **prod still runs the unfixed estimate.** Fixing prod = rebuild + re-pin + ~2-3 min prod-down. **Your decision, nothing is promoted without you.**

**The "unattributed 35 ms" mystery: solved, and the stage-1 theory is dead.** The per-stage profile reconciles with verify to under 1.5%: the block is **normal per-layer GPU compute (36.8 ms/win)**, not a hidden wait. Stage-1's wait is only 8.8% of verify - not the slowdown carrier. The era delta sits in stage-1 compute / waits-xfer territory; leads: CPU-expert wait sensitivity and PLE/NVMe-vs-page-cache overlap. (And the earlier "page-cache dead" verdict is now marked **not decisive** - the eviction tested was 12x smaller than the era delta.)

**The "new class" got demoted - it may not be a box-state class at all.** The old (slow-era) and new (fast-era) runs used **different env settings** (diagnostic flags + GEN_ANCHOR flip). Same engine, same pack, same prompt give **different first-pass text** across those envs. Per your own rule that is a **temp-0 reproducibility fault**, and "boot state sets the class" is **not established**. A read-only code investigation of how env could change output at temp 0 is running.

**Scoreboard:** PROVEN - fix works (device-green); profiler is timing-only/output-neutral; A1's 74.60 ms/win is a clean, correct measurement. OPEN - whether 74.60 is **reproducible** (n=1; the only fix is one more clean boot, ~4-5 min); what sets the old-vs-new output (env lead, repro fault open); fix not deployed to prod.

**When you are free, two decisions queued - all frozen until you say GO:** (1) **promote** the engine fix; (2) measurement: **n=2 clean boot** (proves the speed recovery), or **hunt-env replay** (tests if the old output comes back under old env), or **both in one ~10-min prod-down** (oracle's recommended value). Speed testing stays off until then.## PHASE-C: the "third signature" is a config knob, not a box state (Dec-08 ~17:40, oracle-audited)

**The class mystery is closed in the mundane direction.** `1f2fa267` (today's fast-era output) is the **deterministic `GEN_ANCHOR=1` variant** of `ad834eb0` (old-era output): the anchor fires at exactly the 80322-token reuse boundary and shifts the continuation (18->19 tokens re-read, 188->198 generated). **Your live prod launcher runs `GEN_ANCHOR=1`**, so what today's clean boots produced is exactly what prod is supposed to produce. No box-state "class" behind the output change.

**Promotion wording corrected (build-level result stands):** the champion-vs-previous builds produced byte-identical output **under the same anchor mode** - that equivalence holds. But the phrase "byte-identical cold completion" needs the footnote: the cross-build reference was captured anchor-OFF, while live prod runs anchor-ON, whose cold completion is the anchor variant.

**The old-era instability was real - and worse than we reported, now with a lead.** Corrected count: **14 cold legs gave 11 distinct outputs** (warm separately: 4 distinct; the old "15 of 28" conflated warm into cold). The discriminator the oracle found: **helper fill residency** - fill 7000 puts 3683 tokens resident, fill 7500 puts 3934, and each output family maps 1:1 to a residency. New gate rule going forward: **every temp-0 sha is recorded with fill-mib + residency beside it, and every leg stores the response texts** (`--texts-dir`) - otherwise the words are unrecoverable.

**Decisions waiting for your GO (nothing runs until then):** **P0** - promote the 40B engine fix (rebuild + re-pin + ~2-3 min prod-down; **0 min GPU needed for the decision itself**). **D1 (oracle-recommended, ~6 min)** - one boot proving the anchor knob deterministically flips `ad834eb0` -> `1f2fa267`, with texts stored. Everything speed-related stays frozen until you say GO.
## 2026-12-08 20:3x - k1-vs-k2 (2*lent) re-fire: **VOID - the window did not reproduce and could not**

The operator GOed one window; it ran and came back **inconclusive**, so the castagna-era k1 speedup is **still not re-established** (and still not refuted). Nothing about the Dec-07/08 frozen record has been retired by it.

| | lent2 = 2\*lent CONTROL | lent1 = k=1 TREATMENT | frozen record (Dec-08, clean box) |
| --- | --- | --- | --- |
| engine sha (from the record) | 643e8ef1 | 76fdc2f4 | same pair |
| prefill tok/s (80066 read) | **479.0** (167166 ms) | **535.0** (149650 ms) | 524.0 / 537.2 |
| decode fresh tok/s | 27.5 (258 gen) | 29.1 (259 gen) | 32.3 / 35.2 |
| decode cached tok/s | 29.0 (162 gen) | 30.1 (171 gen) | 34.2 / 38.1 |
| drafts accepted | 174/234, 106/154 | 177/227, 108/173 | 161/243 **both** |
| reply sha | c055ff51 | d3ad1091 | 3a34f959 **both** |
| max_swap_used_mib | **3027** | **3027** | **0** |
| min_avail_mib | 10587 | 10799 | 12700-13300 |
| leg wall_s | 424.995 | 417.825 | 170 / 165 |

**Mechanics were clean; the box was not.** Runner unedited (md5 8993f796… before and after), both arms identity-verified, every step rc=0, zero retries, zero kills. But at preflight the box already had 50/62 GiB RAM used, 11 GiB available and **4.2 GiB swap already in use** with 2 steam instances running; during the legs the engine warned **'only 282 MiB' / '125 MiB of VRAM free at the start of this request'**, the arm elogs logged 9.2 / 16.4 swap events, and **four foreign serve lines landed inside the two leg byte-ranges** (72046 tokens/1008 gen and 73208/1653 — the driver issues exactly one request per leg, so that traffic is not ours).

**Three gates went RED, all decisive:** reply byte-identity (the two arms differ from each other *and* from the frozen sha), acceptance identity, and max_swap = 0. Per standing rule a temp-0 mismatch is a bug-class result, never noise — and here the mechanism is visible: per-layer compute and eviction/offload were both shifting underneath the A/B.

**The shape says it:** the entire apparent +11.7% prefill "win" is the **control collapsing** (−8.6% vs frozen) while the treatment sat at its frozen level (−0.4%). A control degrading 2.4× more than the treatment is a box constraint, not an engine coefficient. Lead (not a claim): the 2\*lent reserve is the thing that costs RAM the box did not have.

**To settle it** (needs a new GO): precondition-gated window — zero swap in use, min_avail ≥ ~13 GiB, no steam, no foreign traffic on :8009, same-boot interleaved arms, n ≥ 2.

**Prod:** restored through the md5-gated launcher; generation 1 verified serving and identity-correct (76fdc2f4…), then **stalled ('prompt read stalled at 53 of 58 tokens for 600s without progress') and the supervisor auto-restarted it**; generation 2 attached ~19:49, engine_pid 691283, exe 76fdc2f4…, and a real completion returns HTTP 200. That stall is a separate prod-health item, not part of the A/B verdict.

## 2026-12-08 21:0x - supervisor false-positive kill: **root cause found, fix in flight (P0)**

**What broke:** at ~19:49 the mixed-pair supervisor SIGTERMed a **healthy** generation and rebuilt the pair - `generation 1: prompt read stalled at 53 of 58 tokens for 600s without progress; restart/refill in 2s`. That request had already finished: the same engine log carries `[strata] done: 4 tokens in 2 s (37.4 tok/s) (length, cancel=False)`.

**Cause (tools/mixed_gpu/pair_supervisor.py):** the read-stall watchdog arms on a read-tick and disarms on only two patterns; **both are unreachable for a small or capped generation**:

| pattern | what it wants | what the engine really prints | state |
| --- | --- | --- | --- |
| `REQUEST_DONE` :39 | `strata serve: prompt N tokens` | scanned **only in the helper log** (:400) - grep of the live engine log: **0 matches** | **dead code** |
| `GENERATION_TICK` :41 | `[strata] label: N of budget\|max ` | `[strata] thinking capped at 4 of max_tokens 8 ...` (server.py:6437) and the end-of-request `[strata] done: N tokens in T s` (server.py:6900) | **no match** |

So a tiny request (60-token prompt, `max_tokens 8`) leaves the tracker armed **forever**, and 600 s of healthy idle looks exactly like a wedged read. Long generations survive by accident - they print `thinking: 217 of budget 49152 (max 65536) tokens`, which does match. Prod runs `--stall-timeout 600` (launcher :79), so **generation 2 carries the same landmine until this is deployed**.

**Fix (fixer lane, CPU-only):** disarm **only on positive evidence** - never on tick absence, because a frozen counter *is* the wedge the watchdog exists for. Match `^[strata] done: ` on the engine stream, repair the misplaced `REQUEST_DONE` scan site, broaden the generation pattern to the real `of max_tokens N` / capped / limited wordings. New regression tests replay tonight's exact log sequence (read tick → done must **not** restart; capped line must disarm) while `test_frozen_read_ticker_restarts_the_pair` stays green.

**Needs your word:** the fix only takes effect on the next prod boot - **~2-3 min prod-down** whenever you say GO. Until then prod can self-kill ~10 min after any small request.

## 2026-12-08 22:3x - CORRECTION to "restored through the md5-gated launcher" (oracle verdict: PROD BOOT EVIDENCE: PARTLY CONFIRMED)

This section corrects wording earlier in this report; nothing above is rewritten or removed.

**The launcher does not enforce the launcher md5.** It has no checksum gate at all - its only refusals are "port 8009 occupied" and "existing socket" (launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh:84-86). The 239-byte boot log carries no gate output. So phrases above like "md5-gated launcher" and the earlier "launcher checksum gate matched" describe an **external pre-check that I ran myself**, which **passed**; they do not describe anything the boot performs. Right value, wrong mechanism.

**What the boot does and does not prove.** It proves the fixed supervisor **code is loaded**: the patched script's mtime 21:06:46 precedes supervisor 9240's start 21:45:40, and all five pids (9240/9271/10223/11750/9334) are alive with start times 21:45:40-43 and were never replaced. It does **not** prove the stall is **cured**: the failure shape - a 192k-context generation - was never re-exercised, and the three short requests all printed "done:". The decisive live proof (generation number and all three pids unchanged past 600 s after a killer-shape request) is **UNRUN** because the operator took prod.

Source: oracle audit `run/a1-audit-20261208/AUDIT-prod-boot-supervisor-fix-20261208.md`, verdict line **PROD BOOT EVIDENCE: PARTLY CONFIRMED** - every reported value reproduced; the "checksum gate" does not exist; the fix's effect on the stall is not demonstrated by this boot. Recorded in the journal at `bench/fault-va/out/live-racedraw-20261204/JOURNAL-live-racedraw-20261204.md` (entry 2026-12-08 22:3x).

### QUALIFIERS to the two correction sections above (2026-12-08 23:0x, after audit RECORD CORRECTIONS: REJECTED)

Three wordings above were too strong or too narrow. They are qualified here; the text above is left as written so the record shows what was claimed and when.

| wording above | correct reading |
|---|---|
| "all five pids ... are still alive ... and were never replaced" | true **at audit time 22:14** only. The audited pids 9240/9271/10223/11750/9334 are **gone**: the pair was replaced by later prod runs and the current state file holds generation 1, supervisor 3089408, engine 3091676, server 3090165, helper 3089415 (attached 22:54). Nothing about those five pids is live today. |
| "its only refusals are port 8009 and an existing socket" | too narrow. The launcher performs **no checksum check at all**; its exits are port/socket/config guards at `:72` (unowned pair child), `:81` (usage), `:88` (missing executable), `:136` (helper readiness), `:142` (second-channel socket), plus the port and socket refusals at `:84-86`. Verified against the current file, not quoted. |
| "`--stall-timeout 600`" listed as a confirmed value | correct as a value, but **600 predates the fix**: the launcher is unchanged since 2026-12-07 21:34 and the pre-fix 19:49:47 stall already fired at 600 s. The flag therefore proves **nothing** about the cure; only the disarming logic is new. |
