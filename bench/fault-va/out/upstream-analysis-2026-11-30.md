# Upstream analysis 2026-11-30 — 3,227 commits grouped, lane triage, conflict surface (phase 1)

Read-only git research on the main tree (branch fixer/residual-separating-20261128). No builds,
no boots, no :8009. Method: git log/rev-list/diff per path, mutually-exclusive subject
classification, and a read-only trial merge (git merge-tree --write-tree, dangling objects only
— no refs/worktree touched). Prerequisite: bench/fault-va/out/upstream-check-2026-11-29.md.
The 29-night record wrote merge-base "548c7e"; the real merge-base is 54828c7efbcdf9474697e70922d851f6707f4b32.

## 0. Refs and counts (verified)

| item | value |
|---|---|
| upstream tip | 8db8753d 2026-11-28 "release prep 0.1.71: strata-inkling" |
| merge-base | 54828c7e 2026-11-06 |
| upstream we lack | 3,227 (2,667 non-merge) |
| ours since merge-base | this branch 7,211 (the 29-night record said 7,337 for main — [U] branch/timing); main = 99c7b83b60 |
| tags | upstream v0.2.23; we carry 0.2.11 (12 behind) |
| layout | upstream 0.2.16 layout move: top level became app/ engine/ terminal/ docs/ tools/ .github/; OUR tree still has src/ include/ serve/ strata_cli/ strata_control/ apps/ packaging/ — any merge drags renames |
| seam symbols (take_drained_tokens/can_keep/stop_keep/cold_fill) | present on main and fixer/answer-room-seam-20261129; NOT on this residual branch |
| shared subjects both sides | 5 (incl. the two STOP fixes) — dedupe before any merge |

## 1. The 3,227 by area (commits touching the area; multi-area commits count twice; pre+post-move paths)

| area | commits | area | commits |
|---|---|---|---|
| engine (new layout) | 786 | docs | 338 |
| tests (all) | 602 | strata_control | 164 |
| src (old) | 635 | app (new) | 125 |
| terminal (new) | 552 | strata_cli | 111 |
| tools | 454 | metal | 90 |
| include (old) | 366 | packaging | 82 |
| apps (GUI) | 266 | sycl | 71 |
| serve (all) | 218 | | |

Theme buckets (mutually-exclusive first-match on 2,667 non-merge subjects, ordered priority):

| theme | n | what it does — key files |
|---|---|---|
| kernels_prefill | 323 | prefill/GEMM/flash-attn kernels for new archs (RDNA2/3/4, sm120, XMX): src/prefill/moe_fused_iq.cu, src/kernels/, include/ |
| inkling/inkling2 | 318 | inkling family CUDA/HIP/Metal work + DSpark/DFlash2 drafters: engine/src, terminal/setup, data/settings-register.json |
| serve_api | 267 | request/tool-call/API handling: serve/server.py (34), serve/frontend.py, src/program/generate.cpp (32) |
| terminal_setup | 183 | Terminal launch screens, setup, settings-register regens: terminal/, strata_cli/ |
| hy4flash | 177 | hy4-flash family engine + terminal work |
| tests | 173 | test suites, soak, fixtures: tests/ |
| monitor_i18n | 123 | Monitor cards/telemetry + localisations: apps/, serve/server.py (33) |
| draft_spec | 121 | MTP/DFlash2 drafter policy: strata_control/drafting.py (21), src/spec/ |
| moe_experts | 112 | CPU expert pool (SSD cold experts, AVX dispatch), expert_source.cpp, STRATA_CPUEXP_*, expert-window retention |
| conv_cache_ssd | 80 | conversation-cache disk tier: spill store + RAM gate + park (#5697), rewind-keep, shared-prefix ckpt; src/program/generate.cpp (17), include/strata/core/conversation_cache.hpp, src/core/conversation_* |
| backend_metal | 72 | Metal kernels/defaults |
| backend_sycl | 71 | SYCL/Intel kernels, persistent SSD spill PR #6524/#6538 |
| backend_hip_amd | 65 | HIP for gfx1103/1150/1151/1201 (NOT gfx906), incl. a small gfx906 slice (below) |
| app_gui | 59 | Tauri app |
| quant_pack | 58 | IQ/K-quant pack tools, IQ4_NL decode |
| docs | 40 | docs edits (excl. regens) |
| pkg_release | 24 | release preps, the layout move, CI |
| cuda_gpu | 24 | plain CUDA fixes |
| sampling_stop | 19 | sampler/stop-string changes |
| other | 358 | [U] mixed residue, mostly bench/data/log lines |

## 2. Lane triage (lane = gfx906 HIP + 3080 helper mixed serving, SSD expert pool cold-fill pins + 8-wide reads, conversation cache RAM+disk, answer_room seam STOP-keep, serve/server.py request handling)

| theme | verdict | reason |
|---|---|---|
| conv_cache_ssd | MATTERS | builds OUR disk/cache tier (#5697 spill store/RAM gate/park, #6833 drop superseded snapshots, #7044 RAM-growing cache, #6733 keep slot, #6764 shared-prefix ckpt, #5862 rewind-keep) — decide ours vs theirs |
| serve_api (request handling) | MATTERS | #5573 early-end STOP hits only its engine; #7060 READY wait moves w/ slow disk; #4759 stalled peer; drain-deadline 503 server_draining; #5924 fit_max_tokens — same server.py regions we re-issue continuations in |
| layer split / mixed NVIDIA+AMD | MATTERS | #7089 lend reserve, #7093 peer expert budget, #6808/#6796 per-device capability in mixed-arch split, #5860/#5864 two-card slots, #5109 drafter sizing on mixed NVIDIA+AMD — our VII+3080 split config |
| moe_experts | MATTERS-partial | adjacent pool ideas (SSD cold experts, expert-window retention, STRATA_EXPERTS_SEQ_READAHEAD #5561, cold-read counters); OUR core files (pool_expert_store.cpp, pool_expert_cache.cpp, pin_budget.hpp, expert_helper_reserve.hpp) have 0 upstream commits — disjoint |
| hip gfx906 slice (in backend_hip_amd) | MATTERS-tiny | #6246 gfx906 HIP-compat stream-priority names; #4153 MI50/VII recognised; #4691 Windows HIP long-path Tensile; #5060 kpack rocBLAS device code; test_gfx906_build_files — take as cherry-picks |
| shared 5 subjects | MATTERS-dedupe | both sides landed: #4677 stop bound every backend; STOP of an ended request never raises (our 71525d6684/ad986ec9ff vs upstream 13eedf5524/bbf97633c8); 2x stall report; qwen35 MMQ margin — never double-land |
| inkling/inkling2, hy4flash | IRRELEVANT | model families we don't serve |
| kernels_prefill, quant_pack, cuda_gpu, 5090 draft policies | IRRELEVANT | RDNA2/3/4 + sm120/5090 DRAFTPOL/PDL paths our gfx906+3080 build never runs |
| backend_metal, backend_sycl, non-gfx906 hip | IRRELEVANT | other backends |
| terminal_setup, app_gui, monitor_i18n, docs regens, pkg_release | IRRELEVANT | app/Terminal/docs surface; SETTINGS.md regen follows register names we lack |

## 3. Conflict surface (trial merge origin/main x fixer/answer-room-seam-20261129; 423 conflicted files; the 3 hot files all conflict)

Upstream's own diff regions: generate.cpp 366 hunks — includes/constants, Options/usage,
Drive/GpuStage, checkpoint_restore, drive_pool*, main() prefill/decode loop (pl_want,
serve_stop_bound, produced_n). server.py 224 hunks — imports, engine lifecycle
(child_env/popen/engine_args), StrataEngine READY/STOP read loop, hip_auto_devices,
openai_chunks/anthropic_events. test_server.py 43 hunks — imports + new test classes.

| file | verdict | detail |
|---|---|---|
| src/program/generate.cpp | COLLIDES — exactly 3 seam points | blk 19927: stdin STOP reader — our stop_keep.store(l.find("keep",5)) vs upstream stop_req.store(true); g_prompt_stop_r… (same line); blk 20235: READY printf — upstream "READY %lld stop hold holdb" vs our "stop keep" (same line; must merge to stop keep hold holdb); blk 22581: request-start reset stop_keep.store(false). DISJOINT: in_shared stop_keep decl (19773/19781), keep print stop_keep.load() && produced_n > 0 && live_ok (28511/28517) auto-merge clean. The other 46 conflict blocks are background churn (872 vs 220 commits), not the seam |
| serve/server.py | COLLIDES — seam + continuation sit in 5 of 13 blocks | blk 1242 self.can_keep vs upstream can_hold/can_hold_batch; blk 1341 READY-parse keep vs hold/holdb; blk 3217 per-request _keep_on_stop/_drained_tokens vs upstream batch branch; blk 3370 STOP send: our send="STOP keep\n" vs upstream's #5573 if proc is not proc0: proc=None — same send site, union needed; blk 6911 thinking/continuation region. Rest disjoint/auto-merged |
| serve/test_server.py | COLLIDES — 2 of 43 | blk 27: import list (upstream adds Vision…, ours adds REASONING_WRAP_UP); blk 5559: ForcedToolChoice continuation-prompt assert — upstream expects …</think>\n\n<tool_call>, ours carries <|im_end|> per the seam contract (same assertion). All 43 upstream class hunks vs our night's ReasoningCloseRetry/stop-keep tests land in the same tail region |

## 4. What the update plan must decide

1. Per-file strategy: (a) our main × upstream (423-file trial) or (b) port upstream's MATTERS
   slices as cherry-picks onto our layout. (b) is the low-risk default: 3 hot files + tiny hip
   slice + layer-split fixes; (a) only if we want their conv-cache disk tier wholesale — then
   reconcile the 3 files first, at the 5/3/2 collision points listed, not by whole-file pick.
2. Are the MATTERS themes wanted at all: adopt upstream's disk conversation tier (#5697/#6833)
   over ours? take #5573/#7060/#4759 server request-handling fixes? take the hip gfx906 slice
   as cherry-picks?
3. Capability-line union: if we ever take hold/holdb, generate.cpp READY + server.py READY
   parser + the can_* flags must carry stop keep hold holdb on BOTH sides; otherwise keep ours
   (stop keep) and reject hold — a decision, not an accident.
4. Version alignment: 0.2.11 vs 0.2.23 (12 tags; engine 0.1.57 → 0.1.71) — stay pinned with
   backports, or a version-bump branch; tag fetch (v0.2.7–9 rejected pre-existing) needs a
   one-time reconcile.
5. Dedupe the 5 shared-subject commits before any merge (both sides landed them differently).
6. Validation on this box (read-only rules kept): gfx906 build-906 + 3080 helper boot on a
   trial port; serve/test_abort_sync.py + test_server.py (ReasoningCloseRetry,
   ForcedToolChoice, stop-keep tests must pass); cold-fill 8-wide read bench leg vs our pin
   baseline; compare vs the promoted nightly binary.
7. [U] 423 conflicted files total (mostly layout-move renames); only 3 files matter for the
   lane — treat the count as "rename noise + 3".
