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
| seam carrier | fixer/answer-room-seam-20261129 @ 0c6b2dde97 (seam worktree /mnt/srcds/Strata-wt-...); seam symbols NOT on this residual branch |
| prod pin | run/champion-pin-20261130-seam, engine sha 36c450bc24..., config prod-config-champion-20261130-seam.json |
| layout | upstream 0.2.16 move: app/ engine/ terminal/ docs/; ours still src/ include/ serve/ |
| tags | upstream v0.2.23, ours 0.2.11 (12 behind) |

## 1. Scope decision per MATTERS theme

Verdicts: [T] take, [D] defer, [S] skip. Conservative default: our prod tuple works and is measured;
every byte taken must pay for itself. Counts: [T] 2, [D] 2, [S] 0 (the IRRELEVANT themes from phase 1 stay
skipped wholesale — inkling/hy4flash/kernels_prefill/metal/sycl/terminal/app/docs-regen).

| theme | verdict | reason |
|---|---|---|
| hip gfx906 slice | [T] | #6246 6520778870 (HIP-compat stream-priority names — engine-side, touches our build path), #4153 3b8355b4b4 (VII recognised in setup — terminal-side, cosmetic for us but tiny). Cherry-pick, engine slice first. #4691 3a772dad17 is Windows-only [S]skip-in-take, #5060 2c6e2c244e is kpack-ROCm packaging we don't use [S]skip-in-take. test_gfx906_build_files: take with 6246. |
| serve_api request handling | [T] | Fixes that land in the exact server.py regions we re-issue continuations in, each independently justified: cb275901bb #5573 early-end STOP hits only its engine (prevents a STOP racing an engine replacement — directly our seam's hazard), 89ef8456aa #7060 READY wait moves with slow disk (our 144k cold rows + disk-tier restores stress exactly this 15-min timeout), 99b1b27b18 #4759 stalled peer frees the handler, 33cfc83aa8 #5924 fit_max_tokens never shortens below answer room. Each is a local hunk; none rewrites the seam. |
| layer split / mixed NVIDIA+AMD | [D] | All four candidates are tagged inkling/inkling-cuda (f36cd62e55 #7093 peer expert budget, ec46ef3b13 #6808/#6796 per-device capability, 2aed34d4e6 #7089 lend reserve, 188aaf7bf7+bbb6e183ac #5109 drafter sizing). Our VII+3080 split works and is measured; #7089's own message says the default went back to 100% by owner decision — no behavioral pressure to take. Defer until a mixed-split bug we actually hit maps to one of these; then it's a single cherry-pick. [U] whether #6808 per-device capability gates touch non-inkling families — check at port time, not now. |
| conv_cache_ssd | [D] | Their disk tier (#5697 64dde763c6+82f764e37f, #6833 f871210582, #7044 6c3f3fbb4f, #6733 keep-slot hooks 8344a1abe3/0c2f9b8ac0 — the latter two are inkling-only, #6764 534acfbcc2 shared-prefix, #5862 rewind-keep) builds a parallel implementation of OUR spill store/RAM gate/park. Taking it wholesale means reconciling two disk tiers AND touching the RegionStream restore-block path — the #1 ranked XDMA fault candidate (§7.6 of the fault record: cudaHostRegister over malloc-backed THP-eligible memory). While the fault is unresolved with 7 events live, any change to the restore path is a confound to every future fault window. Defer until the fault is closed; then re-open as a decide-ours-vs-theirs issue. |
| moe_experts | [D]-partial | Our core pool files have 0 upstream commits — disjoint, no merge pressure. Their adjacent ideas (dc3ace6a0c #5561 STRATA_EXPERTS_SEQ_READAHEAD, expert-window retention, cold-read counters) are opt-in env knobs with no default change; each could be taken as a measured experiment, none is a fix for a bug we have. Defer; revisit after the XDMA fault closes (a MADV_SEQUENTIAL on mapped expert files is exactly the class of page-advice change the fault record warns about near registered ranges). |
| shared 5 subjects | [S] dedupe-skip | Both sides landed them (phase 1 §0, hashes verified 2026-11-30: ours 71525d6684/ad986ec9ff vs upstream 13eedf5524/bbf97633c8 — same subjects, same days; ours carry our tests). Never double-land: exclude both upstream hashes from every port set. |

## 2. Integration strategy

Choice: (c)+(a) hybrid — stay divergent as the standing posture, and run ONE selective cherry-pick
campaign now for the two [T] themes. NOT (b): moving our tree to the 0.2.16 layout first would drag
every one of our 7,211 commits' paths through the rename wall to enable a merge whose 423 conflicted
files are 420 rename-noise + 3 hot files we were going to hand-reconcile anyway — all cost, no benefit
while the layout move buys us nothing we run (we serve the engine, not the app/Terminal surface).

| option | verdict | why |
|---|---|---|
| (a) cherry-pick wanted themes onto our tree | [T] this campaign | 10 commits, all in disjoint regions of server.py/generate.cpp/build files; the 3 hot files' seam regions are NOT in the take-set (S3 keeps them ours) so collisions are mechanical, not semantic |
| (b) full re-merge after moving to new layout | [S] | needs the rename wall + 423-file reconciliation + re-validation of the whole measured tuple to take ~2,667 commits of which we want 10. The layout move itself is deferred as a separate, operator-sized decision; if we ever take it, it is a tree move with NO semantic change, judged by byte-identical behavior, not a merge vehicle |
| (c) stay divergent, port selectively | [T] standing posture | matches the promotion precedent: champion source + minimal hunks, never the unvalidated main delta (the failed 23:2x re-pin proved it) |

### The port campaign — exact commits, order, base

Base: a new branch from our seam carrier fixer/answer-room-seam-20261129 @ 0c6b2dde97 (where the seam
symbols live [M phase-1 §0]) — never from this residual branch, which lacks the seam. Suggested name:
upstream-ports-2026-11-30. The 1030-commit non-merge main delta stays a referenced lane, never bundled.

| order | commit | theme | lands in | expected collision |
|---|---|---|---|---|
| 1 | 6520778870 | #6246 gfx906 HIP stream-priority names | build/HIP-compat + test_gfx906_build_files | none (our tree has no upstream HIP-compat churn) |
| 2 | 3b8355b4b4 | #4153 MI50/VII recognised in setup | strata_cli/setup | none; terminal surface, harmless |
| 3 | cb275901bb | #5573 early-end STOP hits only its engine | serve/server.py STOP send site | COLLIDES — S3.5 merge with our STOP-keep send |
| 4 | 89ef8456aa | #7060 READY wait moves with slow disk | serve/server.py READY read loop | COLLIDES — S3.2 READY parse region |
| 5 | 99b1b27b18 | #4759 stalled peer frees handler | serve/server.py | low; near continuation region |
| 6 | 33cfc83aa8 | #5924 fit_max_tokens answer room | serve/server.py | low; S3.6 thinking/continuation neighborhood |
| 7 | 711a7e9378 + 03e687ace5 [U hash verify at port time; phase 1 record: 29e7643cbf is OURS, do not double-land] | 2x stall report — DEDUPE SKIP | — | our 29e7643cbf/2d38fd6466 already landed; only port if the upstream pair is a superset — verify diff, else skip |
| 8 | a041fd038c | qwen35 MMQ row-id margin — DEDUPE SKIP | — | our 6591725a90 already landed (same subject [M]); skip |
| 9 | 13eedf5524, bbf97633c8 | stop-bound pair — DEDUPE SKIP | — | our 71525d6684/ad986ec9ff are the same subjects [M verified]; skip |

Effective take list after dedupe: 6 commits (6520778870, 3b8355b4b4, cb275901bb, 89ef8456aa, 99b1b27b18, 33cfc83aa8).
Rules: cherry-pick with -x (provenance), one commit per leg, `git show` diff reviewed against our
hot-file regions before each lands, never a merge commit, never a whole-file take of generate.cpp /
server.py / test_server.py. Deferred [D] themes stay off this branch; each re-entry is its own
cherry-pick campaign with its own gates.

### Per-file reconciliation rule (the 3 hot files)

| file | rule |
|---|---|
| src/program/generate.cpp | only 6520778870 touches our neighborhood (build-side); the 3 seam blocks (19927/20235/22581 per phase 1) are NEVER touched by the campaign — seam semantics stay ours per S3 |
| serve/server.py | 4 of 6 ports land here; reconcile at the named blocks (S3.2, S3.5) as union hunks reviewed line by line; all other server.py upstream churn (monitor_i18n, lifecycle) stays out |
| serve/test_server.py | no port lands here directly; but the S3 collision resolutions need new union tests — added by hand in our tail region (ReasoningCloseRetry/stop-keep neighborhood), never by taking upstream's class hunks |

## 3. Collision resolutions, pre-decided

Standing rule: our seam semantics WIN the meaning; upstream wins the mechanism where it is orthogonal.
Seam symbols that must survive every port (verified present on the carrier): take_drained_tokens,
can_keep, stop_keep, keep_on_stop, the stdin-STOP keep parse, the READY 'stop keep' line, the
per-request _keep_on_stop/_drained_tokens, the "STOP keep\n" send, and the exact
<|im_end|>+REASONING_CLOSE continuation pin in test_server.py.

Phase-1 block ids are trial-merge block numbers (origin/main x carrier). "Ours"/"theirs" = carrier/upstream.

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
(PENDING)

## 5. Rollout
(PENDING)

## 6. Risks
(PENDING)
