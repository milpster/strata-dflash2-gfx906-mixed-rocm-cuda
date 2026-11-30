# Upstream update plan 2026-11-30 — phase 2: the integration plan (NO EXECUTION until the operator says go)

Branch fixer/residual-separating-20261128. Plan document only: no code changes, no merges, no builds, no boots.
Inputs: upstream-analysis-2026-11-30.md (phase 1, 43fe672651), upstream-check-2026-11-29.md,
seam-gpu-fault-diagnosis-2026-11-30.md. Tags: [M] measured/read from an artifact, [D] derived from code,
[S] static analysis not run, [U] unresolved.

## Refs (verified phase 1)

| item | value |
|---|---|
| upstream tip | 8db8753d 2026-11-28 (release prep 0.1.71) |
| merge-base | 54828c7e 2026-11-06 |
| upstream we lack | 3,227 (2,667 non-merge); ours 7,211 on this branch |
| seam carrier [MUST-FIX1 corrected] | BASE = afb8a50553 "seam-only isolation: STOP keep + READY keep on the champion source 0c6b2dde97 (3 hunks, no main delta)" = fixer/seam-only-20261130 = the PRE-WINDOW champion's source [M run/champion-pin-20261130-seam/README.md; git grep stop_keep = 5 hits in generate.cpp, 0 in server.py]; after the poolfix promotion the promoted engine pin's source is afb8+fix = 7f68dd9db7, pinned at run/champion-pin-20261130-poolfix (README sha b118f63c [M]) — see the §2 carrier update. generate.cpp seam present; server.py seam ONLY on fixer/answer-room-seam-20261129 @ bc168f6c31 [M can_keep at server.py lines 1252/1342/3009-3010]. 0c6b2dde97 alone carries NO seam symbols [M]. The fault-fix lane also branches from afb8. |
| prod pin [round3b] | run/champion-pin-20261130-poolfix (b118f63c = 7f68dd9db7), config prod-config-champion-20261130-poolfix.json; superseded pre-poolfix: run/champion-pin-20261130-seam (36c450bc...) kept, never deleted |
| layout | upstream 0.2.16 move: app/ engine/ terminal/ docs/; ours still src/ include/ serve/ |
| tags | upstream v0.2.23, ours 0.2.11 (12 behind) |

## 1. Scope decision per MATTERS theme

Verdicts: [T] take, [D] defer, [S] skip. Conservative default: our prod tuple works and is measured;
every byte taken must pay for itself. Counts: [T] 2, [D] 3 (one partial), [S] 1 dedupe (the five
shared-subject pairs). The IRRELEVANT themes from phase 1 stay skipped wholesale — inkling/hy4flash/
kernels_prefill/quant_pack/cuda_gpu/metal/sycl/non-gfx906-hip/terminal/app/docs-regen/pkg_release.

| theme | verdict | reason |
|---|---|---|
| hip gfx906 slice | [T] | #6246 6520778870 (HIP-compat stream-priority names — engine-side, touches our build path), #4153 3b8355b4b4 (VII recognised in setup — terminal-side, cosmetic for us but tiny). Cherry-pick, engine slice first. #4691 3a772dad17 is Windows-only [S]skip-in-take, #5060 2c6e2c244e is kpack-ROCm packaging we don't use [S]skip-in-take. test_gfx906_build_files: take with 6246. |
| serve_api request handling | [T] | Fixes that land in the exact server.py regions we re-issue continuations in, each independently justified: cb275901bb #5573 early-end STOP hits only its engine (prevents a STOP racing an engine replacement — directly our seam's hazard), 89ef8456aa #7060 READY wait moves with slow disk (our 144k cold rows + disk-tier restores stress exactly this 15-min timeout), 99b1b27b18 #4759 stalled peer frees the handler, 33cfc83aa8 #5924 fit_max_tokens never shortens below answer room. Each is a local hunk; none rewrites the seam. |
| layer split / mixed NVIDIA+AMD | [D] | All four candidates are tagged inkling/inkling-cuda (f36cd62e55 #7093 peer expert budget, ec46ef3b13 #6808/#6796 per-device capability, 2aed34d4e6 #7089 lend reserve, 188aaf7bf7+bbb6e183ac #5109 drafter sizing). Our VII+3080 split works and is measured; #7089's own message says the default went back to 100% by owner decision — no behavioral pressure to take. Defer until a mixed-split bug we actually hit maps to one of these; then it's a single cherry-pick. [U] whether #6808 per-device capability gates touch non-inkling families — check at port time, not now. |
| conv_cache_ssd | [D] | Their disk tier (#5697 64dde763c6+82f764e37f, #6833 f871210582, #7044 6c3f3fbb4f, #6733 keep-slot hooks 8344a1abe3/0c2f9b8ac0 — the latter two are inkling-only, #6764 534acfbcc2 shared-prefix, #5862 rewind-keep) builds a parallel implementation of OUR spill store/RAM gate/park. Taking it wholesale means reconciling two disk tiers AND touching the RegionStream restore-block path — the #1 ranked XDMA fault candidate (§7.6 of the fault record: cudaHostRegister over malloc-backed THP-eligible memory). While the fault is unresolved with 7 events live, any change to the restore path is a confound to every future fault window. Defer until the fault is closed; then re-open as a decide-ours-vs-theirs issue. |
| moe_experts | [D]-partial | Our core pool files have 0 upstream commits — disjoint, no merge pressure. Their adjacent ideas (dc3ace6a0c #5561 STRATA_EXPERTS_SEQ_READAHEAD, expert-window retention, cold-read counters) are opt-in env knobs with no default change; each could be taken as a measured experiment, none is a fix for a bug we have. Defer; revisit after the XDMA fault closes (a MADV_SEQUENTIAL on mapped expert files is exactly the class of page-advice change the fault record warns about near registered ranges). |
| shared 5 subjects | [S] dedupe-skip | Both sides landed them (phase 1 §0, hashes verified 2026-11-30: ours 71525d6684/ad986ec9ff vs upstream 13eedf5524/bbf97633c8 — same subjects, same days; ours carry our tests). Never double-land: exclude both upstream hashes from every port set. Base-relative note [M round-2]: the five deduped-ours commits are NOT ancestors of the carrier (they landed after 0c6b2 was cut) — so the skipped upstream pairs leave those fixes absent at the carrier BY DESIGN; the candidate then equals today's champion binary on those paths (no regression), and our copies live on the residual lane. |

## 2. Integration strategy

Choice: (c)+(a) hybrid — stay divergent as the standing posture, and run ONE selective cherry-pick
campaign now for the two [T] themes. NOT (b): moving our tree to the 0.2.16 layout first would drag
every one of our 7,211 commits' paths through the rename wall to enable a merge whose 423 conflicted
files are 420 rename-noise + 3 hot files we were going to hand-reconcile anyway — all cost, no benefit
while the layout move buys us nothing we run (we serve the engine, not the app/Terminal surface).

| option | verdict | why |
|---|---|---|
| (a) cherry-pick wanted themes onto our tree | [T] this campaign | 7 legs: 6 take commits + leg P0 (seam hunks), all in disjoint regions of server.py/generate.cpp/build files (the 3 dedupe pairs never land); the generate.cpp seam blocks are NOT in the take-set (S3 keeps them ours); the server.py seam side arrives as tracked leg P0 from bc168f6c31 (base afb8 has no server.py seam) so S3 collisions are mechanical, not semantic |
| (b) full re-merge after moving to new layout | [S] | needs the rename wall + 423-file reconciliation + re-validation of the whole measured tuple to take ~2,667 commits of which we want 10. The layout move itself is deferred as a separate, operator-sized decision; if we ever take it, it is a tree move with NO semantic change, judged by byte-identical behavior, not a merge vehicle |
| (c) stay divergent, port selectively | [T] standing posture | matches the promotion precedent: champion source + minimal hunks, never the unvalidated main delta (the failed 23:2x re-pin proved it) |

### The port campaign — exact commits, order, base

Base [MUST-FIX1, operator decision recorded]: **afb8a50553** — option (i): afb8 + the seam's server.py
hunks hand-applied as a separate ported leg (P0 below) from the seam branch tip bc168f6c31
(fixer/answer-room-seam-20261129). This matches the promotion precedent exactly (champion source +
minimal hunks): afb8 IS the promoted pin's source, and only its missing server.py seam hunks travel
as a diff. Option (ii) — base bc168f6c31 — is REJECTED: it bundles an 815 non-docs delta (6+ [Engine]
answer_room follow-ups ae1e78de84/577600d5dc/3ca680891d/d893fb0ceb/b38e939c58/010c03285c + merge
cdea737e41 helper-ipc-diet: cold-fill knobs + managed RAM-pool expert lane [M phase-3 refinement])
which would need its own gate pass, not just the 6 ports'. Never from this residual branch — it
lacks every seam symbol [M]. Suggested name: upstream-ports-2026-11-30. The 1030-commit non-merge
upstream delta stays a referenced lane, never bundled.

**Carrier update 2026-11-30 22:15 [M parent-verified]:** the champion has MOVED — afb8a50553 is the PRE-window
reference; the promoted tuple is the fix branch fixer/pool-zap-vs-copy-20261130 @ **7f68dd9db7** (= afb8 +
5 fix commits, pool-zap staging lane). The ports land on **7f68dd9db7** — the fix IS the new champion and the
candidate must carry it, else the campaign re-ships a known-faulty base. The fix delta is engine-side only
(ptr_guard, expert_cache, generate.cpp, hip_compat headers [M diff --stat afb8..7f68]) — NO serve/ changes,
so P0 and all four serve ports are unaffected. One mechanical overlap: 6520778870's target
include/strata/platform/hip_compat/strata_hip.h is also touched by the fix lane (+1 line) — port leg 1 is a
1-line context overlap, git apply --check will confirm it cleanly.

| order | commit | theme | lands in | expected collision |
|---|---|---|---|---|
| P0 | hand-apply seam server.py hunks from bc168f6c31 (can_keep blk 1242/1342, STOP-keep send blk 3009-3010, _keep_on_stop/_drained_tokens, READY keep parse) | seam server.py side (the ONLY source of these [M afb8 grep]) | serve/server.py (+ our seam tests to the tail) | none yet — this leg CREATES the seam side; S3 resolutions then merge the upstream ports INTO it |
| 1 | 6520778870 | #6246 gfx906 HIP stream-priority names | build/HIP-compat + test_gfx906_build_files | none (our tree has no upstream HIP-compat churn) |
| 2 | 3b8355b4b4 | #4153 MI50/VII recognised in setup | strata_cli/setup | none; terminal surface, harmless |
| 3 | cb275901bb | #5573 early-end STOP hits only its engine | serve/server.py STOP send site | COLLIDES — S3.5 merge with our STOP-keep send |
| 4 | 89ef8456aa | #7060 READY wait moves with slow disk | serve/server.py READY read loop | COLLIDES — S3.2 READY parse region |
| 5 | 99b1b27b18 | #4759 stalled peer frees handler | serve/server.py | low; near continuation region |
| 6 | 33cfc83aa8 | #5924 fit_max_tokens answer room | serve/server.py | low; S3.6 thinking/continuation neighborhood |
| 7 | 711a7e9378 + 03e687ace4 | 2x stall report — DEDUPE SKIP | — | our 29e7643cbf/2d38fd6466 already landed; only port if the upstream pair is a superset — verify diff, else skip |
| 8 | a041fd038c | qwen35 MMQ row-id margin — DEDUPE SKIP | — | our 6591725a90 already landed (same subject [M]); skip |
| 9 | 13eedf5524, bbf97633c8 | stop-bound pair — DEDUPE SKIP | — | our 71525d6684/ad986ec9ff are the same subjects [M verified]; skip |

Effective take list after dedupe: 6 upstream commits (6520778870, 3b8355b4b4, cb275901bb, 89ef8456aa,
99b1b27b18, 33cfc83aa8) + leg P0 (seam server.py hunks from bc168f6c31). The campaign's real deliverable
on the server.py side: the seam+fix UNION in one tracked file (the upstream fixes alone are already in
prod's deployed file by another route — V3 refinement, see R5).
Rules: cherry-pick with -x (provenance), one commit per leg, `git show` diff reviewed against our
hot-file regions before each lands, never a merge commit, never a whole-file take of generate.cpp /
server.py / test_server.py. Deferred [D] themes stay off this branch; each re-entry is its own
cherry-pick campaign with its own gates.

### Path rewrite — mandatory step per port leg [MUST-FIX2]

The layout move 4058aa782b (2026-11-17) [M] splits the take set: 99b1b27b18/33cfc83aa8/cb275901bb are
PRE-move (paths already serve/...), 6520778870/3b8355b4b4/89ef8456aa are POST-move (engine/, terminal/).
git cherry-pick does not follow the rename [M phase-3 V1]. Our tree keeps the old layout, so every leg
applies this step: (1) git show --stat <sha> to enumerate paths; (2) rewrite patch headers through the map
below; (3) git apply --check (must pass before touching the tree); (4) apply → git add → git commit -c <sha>
— opens the editor with the upstream message; append "ported from <sha> (path-rewritten)" and keep
the git show's sha line [round-2 corrected form; '-c <sha> -x' is invalid — -x is a cherry-pick flag,
the oracle's scratch test errored on it]; (5) verify the hunk landed live, not on a dead path: grep the
region markers (STOP send, READY parse, hip_compat include guard) at the target file.

| upstream path [M git show] | our path [M exists unless noted] |
|---|---|
| engine/include/strata/platform/hip_compat/strata_hip.h (6520778870) | include/strata/platform/hip_compat/strata_hip.h |
| terminal/setup.py, terminal/tools/test_setup_amd.py (3b8355b4b4) | setup.py, tools/test_setup_amd.py |
| terminal/serve/server.py, terminal/serve/test_ready_deadline.py (89ef8456aa) | serve/server.py, serve/test_ready_deadline.py (NEW file in our tree [M]) |
| docs/DETAILS.md (89ef8456aa) | docs/DETAILS.md (unchanged by the move; optional doc hunk [D] skip — our DETAILS.md carries our measured rows) |
| serve/server.py + tests (cb275901bb, 99b1b27b18, 33cfc83aa8) | serve/... (no rewrite — pre-move) |

Same-name test collisions found while mapping [M]: our tree ALREADY has serve/test_stop_closed_pipe.py
(from our own ad986ec9ff landing; docstring identical to cb275901bb's added file, content differs —
md5 2ad1c64a… vs 9ef1f503…) and serve/test_context_overflow.py (33cfc83aa8 extends theirs, +39 lines).
Rule for these two: port the server.py hunk; for the test, diff ours vs upstream's version and fold in
the missing cases — never let the pick create a shadow duplicate. serve/test_connection_deadline.py and
serve/test_ready_deadline.py are new files and land as-is.

### Per-file reconciliation rule (the 3 hot files)

| file | rule |
|---|---|
| src/program/generate.cpp | only 6520778870 touches our neighborhood (build-side); the 3 seam blocks (19927/20235/22581 per phase 1) are NEVER touched by the campaign — seam semantics stay ours per S3 |
| serve/server.py | 4 of 6 ports land here; reconcile at the named blocks (S3.2, S3.5) as union hunks reviewed line by line; all other server.py upstream churn (monitor_i18n, lifecycle) stays out |
| serve/test_server.py | no port lands here directly; but the S3 collision resolutions need new union tests — added by hand in our tail region (ReasoningCloseRetry/stop-keep neighborhood), never by taking upstream's class hunks |

## 3. Collision resolutions, pre-decided

Standing rule: our seam semantics WIN the meaning; upstream wins the mechanism where it is orthogonal.
Seam symbols that must survive every port — present on afb8 (generate.cpp side) and created by leg P0
(server.py side, from bc168f6c31 [M]): take_drained_tokens,
can_keep, stop_keep, keep_on_stop, the stdin-STOP keep parse, the READY 'stop keep' line, the
per-request _keep_on_stop/_drained_tokens, the "STOP keep\n" send, and the exact
<|im_end|>+REASONING_CLOSE continuation pin in test_server.py.

Phase-1 block ids are trial-merge block numbers (origin/main x the seam carrier fixer/answer-room-seam-20261129 — the trial used that tip; after P0 the ported branch carries the same server.py seam sites).
"Ours"/"theirs" = seam-carrier side (afb8 + P0)/upstream.

### generate.cpp — 3 seam points

| blk | ours | theirs | resolution [pre-decided] |
|---|---|---|---|
| 19927 stdin STOP reader | stop_keep.store(l.find("keep",5)) (+ g_prompt_stop_r… same line) | stop_req.store(true) | UNION: keep their stop_req.store(true) as the unconditional stop signal; ADD our stop_keep.store(l.find("keep",5) != …) beside it. Merged region: on a stdin STOP line, always set stop_req, additionally set stop_keep iff the line carries the keep token. Upstream keeps plain STOP working; our "STOP keep" carries keep. |
| 20235 READY printf | "READY … stop keep" | "READY … stop hold holdb" | Capability-line union: emit "READY %lld stop keep hold holdb" — one line advertising every capability either side parses. Requires BOTH parsers to tolerate unknown trailing tokens (theirs parses hold/holdb, ours parses keep); verify at port time that neither parser is strict about the token list, else make the parsers permissive first [U]. Same on server.py side (blk 1341). |
| 22581 request-start reset | stop_keep.store(false) | (no such line; their reset is stop_req only) | Keep both resets: their stop_req reset + our stop_keep.store(false). Additive, no semantic conflict. |
| 19773/19781, 28511/28517 | in_shared stop_keep decl; keep print stop_keep.load() && produced_n > 0 && live_ok | — | DISJOINT per phase 1 — auto-merge, no action; re-check they auto-merged after each port leg. |

### serve/server.py — 5 collision points

| blk | ours | theirs | resolution [pre-decided] |
|---|---|---|---|
| 1242 | self.can_keep | can_hold / can_hold_batch | COEXIST as two flags: self.can_keep (ours, seam: keep the KV/cache across a STOP) and their can_hold/can_hold_batch (upstream: hold a request's slot for a batch). Different meanings of the same word — do NOT merge them. Set from the READY capability line: can_keep iff "keep", can_hold iff "hold". |
| 1341 READY parse | keep token | hold/holdb tokens | Token-set parse: parse the READY line into a capability SET {stop, keep, hold, holdb} and set each flag from set membership, instead of either positional parse. One merged parser serves both. |
| 3217 | per-request _keep_on_stop / _drained_tokens | batch branch | COEXIST: our per-request state machine stays; their batch branch is a separate code path keyed on can_hold_batch. Union hunk keeps both branches, ours first (seam path unchanged when no batch hold is active). |
| 3370 STOP send | send = "STOP keep\n" | #5573 if proc is not proc0: proc=None | UNION at the same send site: first apply their proc0 guard (never STOP an engine that already replaced ours — cb275901bb), then send our "STOP keep\n" instead of "STOP\n". Order matters: the guard picks the target, the payload carries keep. This is why cb275901bb is IN the take list: it hardens our exact send site. |
| 6911 thinking/continuation | our continuation re-issue + drained-token accounting | their continuation/thinking churn | Ours wins the region; port 33cfc83aa8 (#5924) as a surgical hunk into it, reviewed line by line, not a region take. take_drained_tokens accounting must still hold after the hunk — the new tests in §4 gate this. |

### serve/test_server.py — 2 collision points

| blk | ours | theirs | resolution [pre-decided] |
|---|---|---|---|
| 27 imports | +REASONING_WRAP_UP | +Vision… | Union import line: keep both additions. |
| 5559 | ForcedToolChoice assert expects …</think>\n\n<tool_call> with <|im_end|> per the seam contract (the exact <|im_end|>+REASONING_CLOSE pin) | same assert without the pin | OURS WINS the assert: the seam contract defines the wire bytes; upstream's expectation is the pre-seam string. If upstream later renames the marker, our pin follows with the rename — never silently drops. New union test: assert keep-capability round-trip (READY advertises keep → server sets can_keep → STOP carries keep → drained tokens preserved) — hand-written, added to our tail region beside ReasoningCloseRetry. |

The 43 upstream test-server class hunks (their tail region) are NOT taken; our tail (ReasoningCloseRetry,
stop-keep tests) stays the seam's test home. Both test families run green in §4.

## 4. Validation regime

The gates tonight were byte-identity and quality; the XDMA fault passed under every gate we ran — it needs
SUSTAINED load to show (7 events; in-window inter-arrivals 10/15/18/19/22 min, one per 10-22 min of
sustained load [M fault record §1 event table; the previously cited "10-50 min" band was unsourced — corrected]).
The regime below adds the sustained leg and the memory trail so the same miss cannot repeat. All legs on
:8009 per the standing port rule; stop and boot as separate invocations; kill logic only in on-disk scripts.

| tier | what | gate | catches |
|---|---|---|---|
| G0 build | gfx906 build-906 with the AGENTS.md configure line (ROCm 6.1.0 userspace, never /opt/rocm 7.x; -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906, CMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++). Also 3080-helper (CUDA) side builds for any touched file | compiles; expected ldd: libhipblas.so.2 + libamdhip64.so.6 → /opt/rocm-6.1.0/lib, librocblas.so.4 → /home/srcds/rocm-gfx906-xnack/lib [AGENTS.md] | misbuild against /opt/rocm 7.x |
| G1 unit — serve | serve/test_abort_sync.py; serve/test_server.py in full — ReasoningCloseRetry, ForcedToolChoice (the 5559 seam pin), stop-keep tests, and the new keep-capability round-trip test (S3) must pass | all green | seam regression at the STOP/READY/continuation sites |
| G2 unit — rest | python -m pytest tests/terminal; the setup self-tests touching ported files (e.g. tools/test_setup_* for the #4153 setup change); npm test in apps/host; test_gfx906_build_files (with 6520778870) | all green | terminal/build-file regressions |
| G3 quality — logprob TSV | tools/quant_quality.py run on the pin wrapper (LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib, HSA_OVERRIDE_GFX_VERSION=9.0.6 per bench/ab-v0210/quality/strata-gate-p0-20261129.sh pattern); compare TSV vs the standing refs: A.tsv (Q8_0 ref) and the current-XXS ref F1G-P1V-1.tsv; pattern per quality_night.sh | compare ≈ 0 vs the pre-campaign binary on the SAME pack — the campaign changes no compute path, so any logprob drift is a regression, not noise | byte/behavior drift in prompt/continuation paths (the #5924/continuation hunks) |
| G4 sanity row | bench/fault-va/out/seam-promotion-2026-11-30/sanity_row_promotion.sh: dec144k cold then warm, tg cap 1024, sha-pinned corpus 65594503… and template 3a30fb46…, refuses unless serving engine sha == the new pin (port rule :8009) | cold+warm walls within the pin baseline band; identity asserts pass | perf/identity regression on the big-prompt cold read |
| G5 cold-fill leg | one cold-fill 8-wide read bench leg vs the pin baseline (ab9_driver.py pattern so per-leg memory is recorded) | tps within band vs the recorded pin legs; same driver protocol, same-day window (sha-guarded ledger arbitrates) | expert-pool read-path regression |
| G6 SUSTAINED load — NEW [MUST-FIX4 reframed] | ≥60 min of growing-context agent traffic (the profile that produced the 7 faults [M] + #8 at 19:13 [M parent]), on the candidate pin, consuming the PASSIVE SAMPLER ALREADY LIVE on prod (fault_maps_probe_passive.py, pid 333724 verified live [M], commit 8f2c365c8d) + an engine-log watcher grepping 'Memory access fault' (tr -d '\0' on elogs). NO STRATA_PTR_GUARD (perturbation, fault record §7.4); AMD_SERIALIZE_COPY=3 only if the maps series is inconclusive | (a) NO FAULT-RATE INCREASE vs the champion baseline — the carrier is the FIXED champion 7f68dd9db7 (poolfix), so the champion band under this sustained profile is now ~0 faults [D post-promotion]; ANY baseline-class fault on the fixed carrier is red (the pre-fix framing "expects ~3-6" is superseded — it measured the pre-fix one-per-10-22-min band [M fault record §1]). NUMERIC RED LINE [round-2, kept as the rate-increase ceiling]: red if >6 faults in the 60-min leg, or any in-window inter-arrival <10 min — pass/fail is a count, not a judgment; AND (b) the containment artifact is DELIVERED: ≥1 maps snapshot per fault (the artifact the 7+1 events never had). Leg red only on: rate above the champion band, a NEW fault signature/class, or a fault with no maps capture (instrumentation failure) | the class tonight's gates missed: a lifetime race that only fires under sustained load — now measured against the fixed carrier's zero baseline |
| G7 memory trail | every G4-G6 leg records max_rss_mib, min_avail_mib, max_swap_used_mib, per-card max_vram_mib (VmHWM via clear_refs reset — ab9_driver.py) [operator directive 2026-11-12] | no speed claim reported apart from its memory cost; boot-state confounds (swap residue, page cache, game) named in the record | RAM/VRAM regressions hidden behind a tps win |

Order: G0-G3 CPU/prod-down; G4-G7 need the GPU window (the parent's). On the FIXED carrier G6 expects
ZERO faults — any fault is red per (a) and still owes its artifact per (b); the campaign stops when G6 goes
red — then the fault record is read with the
new containment data BEFORE any promotion, and conv_cache_ssd stays [D]. Byte-identity note (review V4 gap 2):
4 of 6 ports edit the request path every prompt takes, so G4 additionally requires the DEFAULT path (no hold
active, no early-end, plain STOP) to be byte-identical to the pre-campaign binary on the sanity row — G3's
logprob-TSV-vs-same-pack is its compute-side twin [D].

## 5. Rollout

The agent promotes nothing; every step below is staged for the operator's go. Prod goes down only
between subagent turns (AGENTS.md serving-lane rules), and only the parent stops/starts it.

| step | action | guard |
|---|---|---|
| R1 pin | build G0 from the port branch; record engine sha256 into a new run/candidate-pin-YYYYMMDD-upstream-ports/ (rpcw-hip/ + rpcw-cuda/ layout like champion-pin-20261130-seam); pins re-applied per AGENTS.md (verify sha of the core-pin binary at /mnt/srcds/Strata/v0NNNN/build-mixed-gpu/{rpcw-hip,rpcw-cuda} before use; --stage-cpus 3,5,7,9,11,13,15 unchanged) | sha recorded at pin time; binary identity asserted at every later step |
| R2 boot | separate invocation, launcher path never appears in any concurrent kill command; trial config = copy of the CURRENT prod config prod-config-champion-20261130-poolfix.json [round3b] with the candidate pin as exe and a new log path; boot through a launcher only; verify identity from the boot lines (engine path, expected flag lines) BEFORE firing any leg — a surviving launcher serves the wrong tuple silently | STRATA_REFILL_STAGE_ALL=1 present in the config AND /proc/<pid>/environ (the §7.2 fault gate — a tuple without it re-arms the measured fault class); HSA_OVERRIDE_GFX_VERSION=9.0.6, LD_LIBRARY_PATH per AGENTS.md |
| R3 gates | G1-G5 against the candidate on :8009 (sanity_row_promotion.sh pattern: refuses unless serving sha == candidate) | every tier recorded (records dir + ledger pattern), passed/failed/not-run kept apart [CONTRIBUTING.md] |
| R4 sustained | G6+G7: 60-min growing-context agent-traffic leg with the passive sampler armed; supervisor pair state files written so stop-all.sh can find them | per G6's (a)/(b): no fault-rate increase vs the champion band + a containment artifact per fault (the passive sampler); exactly one subagent on the lane |
| R5 promote | operator-only. On go: prod config repointed (repoint_champion_json.py pattern) to the candidate pin, prod relaunched supervised via its launcher, sanity row re-run against live prod, old pin KEPT untouched | prod comes back verified serving (real completion probe, not health-ok) before any subagent is spawned |
| R5b deploy server.py [MUST-FIX3 — NEW] | THE LIVE FILE (run/port0218-server/serve/server.py, 558.6K, mtime 2026-11-23) is a THIRD LINEAGE: it already carries upstream-lineage serve fixes (proc0/#5573 at lines 2576/2698 [M review V3], can_hold/can_hold_batch, ready_deadline, stalled-peer, fit_max_tokens — grep-verified 8 hits, and 0 for can_keep [M this session]) but NO seam. Engine-pin promotion alone NEVER reaches prod with the seam. Procedure: (1) build the UNION server.py = tree server.py (afb8 + P0 seam hunks + ported fixes, S3 resolutions) — the campaign's real server.py deliverable in ONE tracked file; (2) diff UNION vs live deployed — hand-drift in the live lineage that must survive gets folded into the UNION, never lost (live file matches no branch blob [M review]); (3) sha256-pin the UNION into the pin dir; (4) G1 re-run against the UNION file; (5) timestamped backup of the live file, place the UNION (deployment step IS a file copy into run/port0218-server/serve/ — recorded in the promotion record); (6) restart the server process (supervisor pair), live smoke: keep-capability round-trip on :8009 + sanity row. GATE: the operator — the agent prepares backup+diff+shas; every deployment act is operator-signed | UNION == deployed == the G1-tested file, all three shas equal in the record; live hand-drift either preserved or its removal named |
| R6 rollback | any gate red → stop-prod.sh / stop-all.sh (on-disk kill logic, TERM supervisors via their state files first), rollback to the PROMOTED CHAMPION: run/champion-pin-20261130-poolfix (b118f63c) + prod-config-champion-20261130-poolfix.json — one boot via the launcher's STRATA_PROD_BIN/STRATA_PROD_CONFIG env pair [M verified in launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh:36/39] — AND restore the timestamped server.py backup from R5b step 5, relaunch, sanity row. NEVER roll a 7f68-based candidate back to the pre-fix seam pin (36c450bc) — that reintroduces the closed XDMA fault; the older pins (champion-pin-20261130-seam, -20261129-seam, -20261129, -20261128) are history, NEVER deleted or overwritten, and not fault-safe rollback targets | rollback is a repoint + relaunch, never a rebuild; measured < 5 min by the 2026-11-30 promotion windows' stop/boot cycle times [M] |

## 6. Risks

| risk | severity | control |
|---|---|---|
| XDMA fault × taken themes | HIGH | The 6-commit take set touches NO H2D path (server.py request handling + build names only) — the fault's ranked candidates (fault record §7.6: (1) Stager-ring/hand[] slot freed under a queued copy; (2) the RegionStream restore-block registered range — cudaHostRegister over malloc-backed THP-eligible memory at src/core/conversation_file.cpp:1876, armed via STRATA_SESSION_RESTORE_PINNED=1; (3) pool VMA = the window-7/8 class) are all conv_cache/prefill-side. This is the second, independent reason conv_cache_ssd is [D]: its restore-block edits sit exactly on candidate 2 and would poison fault attribution while the passive window is open. G6 exists to catch any surprise. |
| the 1030-commit unvalidated main delta | MED | Separate lane, referenced not bundled [operator promotion precedent: champion+seam only; the failed 23:2x re-pin of the raw delta proved it]. Nothing in this plan merges origin/main; if its content is ever wanted it goes theme-by-theme through this same gate ladder. |
| 12-tag version gap (0.2.11 vs v0.2.23, engine 0.1.57→0.1.71) | MED | Decision recorded: stay pinned, backport what matters (this plan's [T] list IS the backport). A version-bump branch is only justified by the layout-move decision (S2), which is the operator's, not this plan's. Tag fetch needs a one-time reconcile (v0.2.7-9 rejected as pre-existing local tags [M check-2026-11-29]) — housekeeping, not in this campaign. |
| 5 shared-subject double-landing | MED | Verified hash pairs [M]: 71525d6684↔13eedf5524, ad986ec9ff↔bbf97633c8, 29e7643cbf+2d38fd6466↔711a7e9378+03e687ace4, 6591725a90↔a041fd038c (upstream carries more in the family: 14dd746f6a, 697b6d67a7, e4138c1c4d, 9f0056e412, afaaa77378 — check at port time whether the extra sizes help our MMQ path; ours is off anyway [Docs 0244af5714: MMQ off in both arms]). Rule: subject-pair check (the comm one-liner from this session) before every port leg; upstream pair stays excluded from the take set. |
| base error (0c6b2dde97 named where afb8 is required) | HIGH → CLOSED by MUST-FIX1 | Phase-3 V2 [M]: 0c6b2dde97 carries NO seam symbols; base is now afb8a50553 (= promoted pin source, generate.cpp seam only) + leg P0 hand-applying the seam's server.py hunks from bc168f6c31; option (ii) (base bc168f6c31, accepting the 815-non-docs delta incl. merge cdea737e41) rejected — it needs its own delta gate. Control if reopened: verify seam symbols (stop_keep/can_keep/take_drained_tokens) in `git grep` at the chosen base BEFORE the first port leg |
| deployed server.py third lineage — the ports never reach prod | HIGH | Phase-3 V3 [M]: run/port0218-server/serve/server.py (the file :8009 actually serves) carries upstream serve fixes + 0.2.16/17 markers but NO can_keep, and matches no branch blob — engine-only promotion leaves the seam out of prod while the tree says otherwise. Control: R5b makes the UNION deployment an explicit, backed-up, sha-pinned, operator-gated step; until R5b runs, the campaign's deliverable is the UNION FILE itself (state it in every report so no one claims the seam is live on :8009 before deployment) |
| READY capability line breaks a strict parser | LOW | S3 blk 20235/1341 union emits "stop keep hold holdb"; the permissive-parse verification is a pre-condition of the first port that touches the line (89ef8456aa), and G1's stop-keep/round-trip tests fail loudly if a parser rejects it. |
| hold/holdb semantics enter by accident | LOW | Flags coexist (S3 blk 1242) but NO port in the take set enables batch hold; the capability is advertised only, our behavior unchanged. If we ever want real hold, it's a new theme with its own triage. |
| boot-state confounds in G4-G7 legs | LOW | Named in every record (swap residue, page cache, game on iGPU costs 3-5 GiB system RAM not VRAM [AGENTS.md]); comparable-legs-only rule, sha-guarded ledger arbitrates. |

## 7. Decision summary for the operator

| question | plan's answer |
|---|---|
| merge or port? | port; 6 commits; full re-merge and the layout move both [S] |
| their conv-cache disk tier over ours? | no (defer until the XDMA fault closes) |
| server request-handling fixes? | yes: #5573, #7060, #4759, #5924 |
| gfx906 slice? | yes: #6246 + test files, #4153; skip Windows #4691 and kpack #5060 |
| hold/holdb? | advertise the union line, keep our keep semantics, enable nothing |
| version bump? | no; stay 0.2.11 + backports |
| base? [MUST-FIX1] | afb8a50553 (= the promoted pin's source, generate.cpp seam) + leg P0 hand-applies the seam's server.py hunks from bc168f6c31; option (ii) (base bc168f6c31) rejected — 815 non-docs delta incl. merge cdea737e41 needs its own gate |

---

## Review — phase 3 (oracle, 2026-11-30; read-only verification, no builds/boots/:8009)

Method: git provenance on the bench repo (branch fixer/residual-separating-20261128 @ 1e40ff5077),
blob-level grep of the seam carrier, the seam-only branch, upstream 8db8753d, and the LIVE deployed
server.py (run/port0218-server/serve/server.py, the file pid 1006407 serves on :8009); script and
process existence checks. Tags as in the plan.

### V1. Scope — APPROVED with one path fact the plan omits

- All 6 take commits exist with matching subjects and dates [M: git show]. Take-set is honest:
  6520778870 (1 file, 2 insertions, engine/include/strata/platform/hip_compat/strata_hip.h),
  3b8355b4b4 (terminal/setup.py + test), cb275901bb (serve/server.py +3), 99b1b27b18 (server.py +11
  + test), 33cfc83aa8 (server.py +24 + test). Nothing taken that the prod tuple does not run; the
  defers (layer-split inkling-tagged, moe_experts disjoint — 0 upstream commits on
  pool_expert_store/cache [M]) are justified by phase 1's triage.
- **Path fact [M]: 89ef8456aa (#7060) lands in terminal/serve/server.py and test_ready_deadline.py;
  cb275901bb, 99b1b27b18, 33cfc83aa8 land in serve/... but are dated 11-16/11-17, i.e. PRE-move
  (layout move is 4058aa782b) — mixed pre/post-move paths across the take list.** git cherry-pick
  does not follow the layout rename: every port leg needs a path rewrite onto our old layout
  (serve/, src/), which the plan's rules do not state. Mechanically small (the hunks are local),
  but it must be an explicit step, else legs fail to apply or land in dead paths.

### V2. Strategy — REJECTED AS WRITTEN (base is wrong); port-over-merge itself is sound

- The port-not-merge choice and the (b)-rejection are sound and match the promotion precedent
  (champion source + minimal hunks; the 23:2x re-pin failure) [D].
- **The stated base is factually wrong [M]: 0c6b2dde97 does NOT contain the seam symbols.**
  git grep at 0c6b2dde97: stop_keep/can_keep/take_drained_tokens absent from generate.cpp and
  server.py (only a tests/terminal/test_models_move.py string match). The seam lives in:
  afb8a50553 = fixer/seam-only-20261130 (ONE commit on 0c6b2dde97, 25 insertions in generate.cpp
  only — per run/champion-pin-20261130-seam/README.md this IS the promoted pin's exact source), and
  fully in fixer/answer-room-seam-20261129 @ bc168f6c31 (server.py can_keep/STOP-keep sites
  verified at lines 1252/1342/3009-3010 [M]) which is an ancestor of main (main = bc168f6c31 + 1
  docs commit = 99c7b83b60 [M]). Phase 1 §0's "seam symbols present on the seam branch" is correct;
  the plan's contraction of that to "carrier 0c6b2dde97" is the error.
- Correct base: **afb8a50553** (matches the promoted engine pin exactly; generate.cpp seam present)
  — but note afb8's server.py carries NO seam (the seam's server.py side exists only on the seam
  branch / main). The plan's server.py collision resolutions (can_keep, STOP-keep send, blk 1242/
  1341/3370) presuppose the seam-branch server.py. So the port branch must either start from
  bc168f6c31 (seam branch tip, server.py seam included, +1030 docs/engine commits vs 0c6b2 — the
  plan explicitly refuses that delta) or afb8 + a hand-apply of the seam's server.py hunks. This
  must be decided and written down before go.

### V3. Collisions — resolutions semantically CORRECT; one deployment-reality gap

- Union-at-STOP-send verified sound [D]: upstream #5573 hunk is exactly 'proc0 = self.proc' at
  request start + 'if proc is not proc0: proc = None' before the send; our 'STOP keep' replaces
  stop_line content. Guard-then-payload order preserves both. can_keep/can_hold coexistence works:
  both parsers are set-membership ('"hold" in f[2:]' upstream line 913-914, '"keep" in f[2:]' ours
  line 1342) — the plan's [U] strict-parser worry resolves to SAFE (trailing tokens tolerated on
  both sides). test 5559 ours-wins is right (seam contract owns the wire bytes).
- **Deployment gap [M]: the LIVE server.py (run/port0218-server/serve/server.py, what prod actually
  serves, mtime 2026-11-23) already contains upstream-lineage code the seam tree lacks: proc0 (#5573),
  can_hold/can_hold_batch + holdb parse, ready_deadline (#7060 machinery), stalled-peer handling
  (#4759), fit_max_tokens/answer_room (#5924), 0.2.16/0.2.17 markers — and NO can_keep.** It matches
  no branch blob [M: md5 sweep]. The plan never states what happens to this file at R5: the ports
  target the tree's server.py, but prod runs this hand-maintained one. Either the union file is
  produced and deployed deliberately, or the ports never reach prod. MUST be specified.

### V4. Validation — ladder strong; two gaps

- G6 is executable [M: sampler script exists, pid 333724 live 38+ min, pattern matches]; G4 script
  exists with the sha-guard (refuses unless /proc/pid/exe sha == pin) [M]; ledger exists at
  bench/ab-v0210/rpcprof/ [M] (plan cites the v21 pattern loosely — driver actually verified at
  ab-v0210/rpcprof/ab9_driver.py).
- **Gap 1 (gate definition): the fault is IN the champion base (fault record: 7 events, one per
  10-50 min under growing-context load). A 60-min zero-fault gate would fail ~2-6 times EVEN IF the
  ports are perfect — the plan's own "if G6 faults, the campaign stops" would stop a good campaign
  on a pre-existing fault.** Reframe: G6 passes on (a) no fault-rate increase vs the 7-event
  baseline AND (b) ≥1 maps snapshot captured per fault (the containment artifact). The plan already
  contains (b); (a) must replace the zero-fault wording.
- Gap 2: the byte-identity oracle gate from past promotions (AGENTS.md default-path rule) is only
  partially restated — G3's logprob-TSV-vs-same-pack is the compute equivalent, but the plan should
  state explicitly that the DEFAULT path (no hold active, no early-end, plain STOP) is
  byte-identical to the pre-campaign binary on the sanity row, since 4 of 6 ports edit exactly the
  request path every prompt takes.

### V5. Risks — deferral reasoning SOUND; one missed item

- conv_cache_ssd deferral: confirmed [M: fault record §7.6 lines 344-345 — restore-block
  cudaHostRegister over malloc-backed memory at src/core/conversation_file.cpp:1876, armed via
  STRATA_SESSION_RESTORE_PINNED=1]. Taking it during an open fault window would poison attribution.
  Correct call. XDMA non-intersection of the take set verified [D: all 6 commits touch
  server.py/setup/header-names only, no H2D/copy path].
- Missed item: none of the take-set risk table covers the V2/V3 facts above — the wrong base and
  the deployed-file gap are both absent from §6. They are the two largest real risks of the campaign.

### MUST-FIX before the operator's go

1. Fix the base: 0c6b2dde97 → afb8a50553 (seam-only, = the promoted pin source), and decide where
   the seam's server.py hunks come from (afb8 lacks them; the seam branch has them + 1030 commits).
2. Add an explicit path-rewrite step for every port leg (pre/post-move layout mix in the take set).
3. Specify the deployment of server.py changes at R5 (the live run/port0218-server file is a
   third lineage that already has the upstream fixes but not the seam — the union must be built
   and placed deliberately, or the ports never reach prod).
4. Reframe G6's pass criterion to no-rate-increase + containment artifacts (not zero faults).

Verdict: scope APPROVED, strategy REJECTED-AS-WRITTEN (base error, fixable in one line + one
decision), collisions APPROVED (semantics; deployment gap flagged), validation APPROVED WITH GAPS
(G6 criterion), risks APPROVED (two new items added). Not ready for go until the 4 MUST-FIX items
land — all are documentation/decision items, no re-planning of the campaign itself is needed.
### Refinement (post-draft verification, same session)

- The plan's description of the seam branch delta as "1030 docs commits" is wrong [M: git log
  0c6b2dde97..fixer/answer-room-seam-20261129 — 215 [Docs], 815 non-docs, including 6+ [Engine]
  answer_room seam follow-ups (ae1e78de84 STOP-keep, 577600d5dc live_ok guard, 3ca680891d STOP-keep
  test, d893fb0ceb, b38e939c58, 010c03285c run-ahead) and merge cdea737e41 (helper-ipc-diet into
  main: cold-fill knobs + managed RAM-pool expert lane)]. So MUST-FIX 1 sharpens: neither clean
  option exists — afb8 (the promoted pin source) has the generate.cpp seam but NO server.py seam;
  the seam branch has both but rides an 815-non-doc delta including a lane-affecting merge. The
  campaign needs an explicit operator decision: (i) afb8 + hand-apply the seam's server.py hunks
  (matches the promotion precedent exactly — champion+seam only), or (ii) seam tip and accept the
  delta in the candidate (needs its own gate pass on the delta, not just the 6 ports). Option (i)
  is the one consistent with the precedent and the champion-pin README; the plan should name it.
- V3's union-at-STOP-send resolution gains a note: cb275901bb's proc0-guard is one of the pieces
  the LIVE server.py already carries (proc0 at line 2576/2698 [M]) — reinforcing MUST-FIX 3: part
  of the campaign's value is ALREADY in prod's deployed file by a different route. The campaign's
  real deliverable on the server.py side is the seam+fix UNION in one tracked file; state it.
- No other changes to the draft's verdicts. The 4 MUST-FIX items stand; MUST-FIX 1 now carries the
  option analysis above.

---

## Round-2 review — phase 3 (oracle, 2026-11-30; repairs 4df9bcf2b0..d86bface5c verified read-only)

Method: same as round 1 — git provenance and blob greps at afb8a50553/bc168f6c31/8db8753d, the live
deployed file, the fault record §1/§7.1; plus one syntax test of the plan's own command in a scratch
repo under /tmp/opencode (no Strata tree writes).

### FIX1 — the base — VERIFIED [M]
- afb8a50553 named in all four claimed places: Refs table, §2 base paragraph, the port-table P0 row,
  the §7 decision row. The Refs-table claims check out: stop_keep 5 hits in generate.cpp / 0 in
  server.py at afb8 [M round-1 grep]; can_keep at bc168 server.py 1252/1342/3009-3010 [M].
- Option (ii) rejection is correctly reasoned (815 non-docs incl. merge cdea737e41 [M round-1]).
- P0 leg: close to complete but under-specified — the seam server.py side arrived in ONE commit
  (010c03285c, 54+/1- in server.py [M]) and the full afb8→bc168 serve/ delta is FOUR files
  (server.py 65+/4-, test_abort_sync.py +70, test_server.py +99/2, test_stop_closed_pipe.py +84;
  315+/7- total [M]). P0 names the server.py symbols but not the test files; G1's own gates
  (test_abort_sync + test_server seam tests) require those two files to travel with P0. SHOULD-FIX:
  state P0 as "the afb8→bc168 serve/ delta, 4 files, 315+/7-" (or name the commits) — one line.

### FIX2 — path rewrites — VERIFIED with one literal defect
- The mapping table is correct [M: all four target paths exist in our tree].
- Procedure steps (1)-(3) and (5) are executable as written. **Step (4) is NOT: 'git commit -c
  <sha> -x' is invalid git syntax [M: scratch-repo test — 'error: unknown switch x'; -x belongs to
  cherry-pick, not commit].** The intent (provenance) is clear; the command as written errors.
  Replace with: apply → git add → git commit -c <sha> (edit message to append "ported from <sha>"),
  or cherry-pick -x on a temp index. MUST-FIX (one line).
- Same-name test collisions: test_context_overflow.py is REAL at the port base [M: the file exists
  at afb8, upstream 33cfc83aa8 adds +39 to theirs]. test_stop_closed_pipe.py is ABSENT at afb8 [M]
  — the collision becomes real only because P0 should carry the seam branch's copy (part of the
  4-file delta above); the plan's md5 pair (2ad1c64a ours / 9ef1f503 upstream) verified [M]. The
  fold-in rule is right; its precondition (P0 carrying the seam test bundle) should be stated.

### FIX3 — R5b deployment — VERIFIED [M]
- All six steps named with their gates; UNION == deployed == G1-tested with equal shas recorded;
  live hand-drift preserved-or-named; timestamped backup; R6 explicitly restores it; every
  deployment act operator-signed (matches the lane rule: the agent promotes nothing). The
  third-lineage facts re-verified: live file carries proc0/hold/holdb/ready_deadline, 0 can_keep
  [M]. No gaps found.

### FIX4 — G6 criterion — VERIFIED with two defects
- (b) containment-artifact gate and the sampler facts are solid (pid 333724 verified live round 1;
  capture #8 at 19:13:08 exists in the fault record §7.1 [M]).
- Defect 1 — **SURVIVING MUST-FIX: the R4 rollout row's guard column still reads 'zero faults +
  maps trail recorded', directly contradicting the reframed G6 (line ~174-178: baseline faults
  expected and pass).** An operator gating on the rollout table would stop a good campaign — the
  exact failure mode round 1 demanded removed. One-line fix: align R4's guard with G6's (a)/(b).
- Defect 2 — the band citation: §1's event table shows in-window inter-arrivals of 10, 15, 18, 19,
  22 min (five events in 65 min, then an 11.3 h quiet gap, then two events 19 min apart) [M]. The
  "one per 10-50 min [M fault record §1]" sentence exists in no fault-record line — the 50-min edge
  is unsupported. The criterion is still measurable (band ≈ 10-22 min in-window → a 60-min leg
  expects ~3-6 baseline faults), but SHOULD-FIX: correct the citation and state the numeric red
  line (e.g., red if > 6 faults in 60 min or any in-window inter-arrival < 10 min), so the leg's
  pass/fail is a count, not a judgment.

### New finding (not a repair defect): the dedupe-skip justification is base-relative
- The 5 "ours already landed" commits (71525d6684, ad986ec9ff, 29e7643cbf, 2d38fd6466, 6591725a90)
  are NOT ancestors of afb8a50553 [M: merge-base checks]. They landed on the residual and seam
  branches AFTER 0c6b2 was cut. On the port branch, skipping the upstream pairs leaves those fixes
  absent — identical to the champion binary today, so NO regression, and the skip decision stands.
  But the plan's stated reason ("ours already landed") is true only of the residual lane, not the
  campaign base. SHOULD-FIX: one sentence — "skipped pairs are absent at afb8 by design; the
  candidate equals the champion on those paths; our copies live on the residual lane."

### Verdict
FIX1 VERIFIED (P0 spec precision: should-fix), FIX2 VERIFIED (commit-syntax must-fix), FIX3 VERIFIED,
FIX4 VERIFIED (R4 leftover must-fix; band citation should-fix). Two surviving MUST-FIX items, both
one-line edits; three SHOULD-FIX precision items. Campaign design unchanged and sound.

### Round-2 refinement (same session, post-draft checks)

- FIX2 step (4) corrected form, for the record: `git commit -c <sha>` opens the editor with the
  upstream message — append "ported from <sha> (path-rewritten)" and keep `git show`'s sha line;
  or `git cherry-pick -x <sha>` BEFORE any path rewrite fails, then re-do the rewrite as a fixup.
  Either satisfies the provenance rule; the plan should print one of them verbatim.
- The P0 one-commit fact (010c03285c, 54+/1-) covers only server.py; the remaining 11/3 lines of
  the server.py delta and all 3 test files come from other seam commits (3ca680891d tests, and the
  seam-branch copy of ad986ec9ff's test_stop_closed_pipe.py). The 4-file 315+/7- framing is the
  safer spec: it is exactly what git diff afb8a50553 fixer/answer-room-seam-20261129 -- serve/
  produces [M], and it is reviewable as one artifact before it lands.
- Confirmed no new must-fix beyond the two in the draft. Ready-for-go call: after the two one-line
  MUST-FIX edits land (R4 guard text; the commit-syntax line), the plan is ready for the operator's
  go/no-go — the campaign itself needs no further re-planning.
