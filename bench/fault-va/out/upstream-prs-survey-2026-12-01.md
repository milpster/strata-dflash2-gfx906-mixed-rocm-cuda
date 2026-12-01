# Upstream PR survey 2026-12-01 — open + recently closed, triaged for adoption

Read-only recon. No code, no build, no boot, nothing touched on :8009. Branch fixer/residual-separating-20261128.
Inputs: phase-1 commit analysis (upstream-analysis-2026-11-30.md), the update plan (upstream-update-plan-2026-11-30.md).
The 6 ports + P0 in the plan are DONE and not candidates here.
Tags: [M] measured/read from an artifact, [D] derived from our code, [S] static analysis not run, [U] unresolved.

## Method and reach

gh is NOT authenticated on this box [M]. Used the GitHub REST API (unauthenticated, 60 req/h) plus local greps.
Paged the whole open queue and 300 recently closed PRs with bodies, then filtered against our surfaces [M].
Bothered to check each ADOPT premise against our tree with grep [D] — three premises hold, one did not (#7088).

| fact | value |
|---|---|
| open PRs | 745 [M search] |
| merged since 2026-11-15 | 5 [M: #4534, #4522, #4549 + 2] |
| closed unmerged since 2026-11-24 | 131 [M search] |
| closed PRs scanned (bodies) | 300 (all of 2026-11-24..12-01) |
| PRs given a row here | 40 |
| our tree | 0.2.11-based, layout serve/ src/ include/ (pre-0.2.16); upstream rows use engine/ or terminal/serve/ |

Upstream's PR queue is a suggestion box, not a merge queue: they commit to master directly and close most PRs unmerged.
Adopting from an open PR means adopting unreviewed code. The two we already ported this week (#4153, #6246) are
themselves closed-unmerged [M] — the port-from-PR-head pattern is confirmed.

## Triage

| PR | status | verdict | reason | surface |
|---|---|---|---|---|
| #6107 | open | **ADOPT** | per-read HTTP body deadline (STRATA_HTTP_BODY_S, 60 s); our server has no handler timeout at all [D], a dead agent body pins a handler thread forever | serve/server.py (+22, old layout = ours) |
| #6471 | open | **ADOPT** | admit-phase early exit drains BADM but never sends STOP; our `finally` branch is byte-for-byte the same defect [D] — an abandoned BGEN prompt is read to its end | serve/server.py (+3) |
| #7546 | open | **ADOPT** | tool_choice none keeps the tools prefix; our code sets tools=None [D :8792/:9065] so the cached prefix diverges on every compaction turn and the pool re-reads it | serve/server.py, frontend prompt |
| #7243 | open | WATCH | run-config max_tokens published as the answer cap in /v1/models; blocked: our tree has no #6703 output_cap [D], so it is a two-step port | serve/server.py (+43) |
| #6137 | open | WATCH | device-off-bus ends the engine without unwinding (release_gpu_waits never returns); our exact fault class, but it changes fault behavior = confound | generate.cpp, verify.cpp, server.py |
| #6135 | open | WATCH | names device-lost; also fixes a double free of GPU-readable pinned memory — corruption class, read before the next fault window | pinned/verify |
| #2481 | open | WATCH | blocked console stdout stalls the request lifecycle (cancellation, admission release); broad writer refactor | generate.cpp, server.py |
| #5495 | open | WATCH | an orphaned picture encode holds every request | serve/server.py |
| #4307 #4306 | open | WATCH | engine unload / sessions surviving unload; overlaps our pool + answer room | serve/server.py |
| #4196 | open | WATCH | batch waits stay alive, cancel before admission | serve/server.py |
| #3945 | open | WATCH **CONFLICT-RISK** | park moves the checkpoint buffers it holds instead of copying (copy boundary) | checkpoint copy |
| #3711 | open | WATCH **CONFLICT-RISK** | reuse warm pages for slot copies and superseded parks (copy boundary) | park/copy |
| #3553 | open | WATCH **CONFLICT-RISK** | HIP helper reads pinned expert rows in place; 996-line hybrid runtime + expert_cache/expert_source | pool copy boundary |
| #2963 | open | WATCH **CONFLICT-RISK** | RAM copy page-locked in slices when one page-lock is refused (pin/XDMA class; fault window) | expert_source, pinned.cu |
| #6458 | open | WATCH **CONFLICT-RISK** | STRATA_FILL_STAGED: mapped blobs to GPU through pinned buffers | fill/pin |
| #7384 | open | WATCH **CONFLICT-RISK** | STRATA_FILL_BATCH parallel cold fill through pinned staging; our cold fill is ours | expert_cache/source |
| #7180 | open | WATCH **CONFLICT-RISK** | batch slots borrow VRAM from the expert cache (generate.cpp +355) | pool/slots |
| #5691 | open | WATCH | STRATA_VRAM_CALIB sizes each card's reserve from measurement; opt-in, our reserve is tuned | generate.cpp (+226) |
| #5341 | open | WATCH | credit reserved hugepages when the arena weighs RAM; we do reserve hugepages [D dsv41] | expert_source/arena |
| #7381 | open | WATCH | do not evict resident experts for a small prompt (prefill scratch vs resident pool) | pool |
| #7036 | open | WATCH | end-token-written-as-text opt-ins; our keep seam covers the server side only | serve + engine |
| #7148 | open | WATCH | soft landing for the thinking budget; reasoning-seam behavior change = confound | serve/server.py |
| #4040 #7015 | open/#7015 closed | WATCH | lookup windows past 8; our kVerifyMaxT == 8 [D], #7015 is the crash fix for going past it | verify.cpp |
| #7577 | open | WATCH | invoke-dialect tool calls inside reasoning; only bites if a served model drifts | frontend.py |
| #7088 | open | SKIP | gfx906 P2P name mapping; our peer_experts.cpp has none of those calls [D] — their file is newer | hip_compat |
| #7304 #7309 | open | SKIP | MI50 helper as a plugin DLL: Windows cross-runtime (HIP 5.7 + 6.x in one box); we run one 6.1.0 runtime | plugin/helper |
| #7310 | open | SKIP | zero-P2P --peer-device signaling; CUDA kernels, upstream's GPU peer path, not our socket helper | peer_experts (CUDA) |
| #3552 | open | SKIP | file-tier tail skip while a helper is attached — their helper tier, we have none | expert dispatch |
| #7434 | open | SKIP | helper placement vs auto layer-split; we set the split explicitly and never use --expert-cache-device auto | serve/engines.py |
| #7028 | open | SKIP | CPU core count by sibling list: Arm/Thor topology, our x86 box is correct | pool.cpp |
| #7482 | open | SKIP | AVX2 Q2_0 expert kernel; our tree already has the AVX2 and AVX1 rungs (#1699) [D expert_layout.cpp:394] | cpu expert |
| #6338 | open | SKIP | AVX2 Q4_K/Q5_1 dot lookup; src/quant/x86 absent here and our pool runs Q2_0/IQ | quant/x86 |
| #7382 #7579 #7346 | open | SKIP | conversation disk tier: our pool replaces it; touching the restore path confounds the XDMA fault | conv cache |
| #5118 #3882 | open | SKIP | DFlash2 serve/split enablement; our DFlash runtime already serves | drafting |
| #5189 #4939 #1536 | open | SKIP | answer room / reasoning wrap-up / reply reuse: our seam already implements all three | serve |
| #7062 | open | SKIP | reply floor is a field the desktop host sends; our host does not | app host |
| #7589 | open | SKIP | CMA pages in the RAM guard: gfx12 chunk + Kexec HandOver kernels, not this host | prompt chunk |
| #7534 | open | SKIP | BDONE decode-time metric for budget stops only | metrics |
| #7547 | open | SKIP | NVIDIA prompt-chunk VRAM rule for --peer-device | prefill chunk |
| #6427 #3869 | closed unmerged | SKIP | DFlash2 on a layer split / serve enablement; superseded by our runtime | drafting |
| #6324 | closed unmerged | SKIP | helper placement; replaced by open #7434 | serve |
| #7189 | closed unmerged | SKIP | bundle libgomp with the engine: packaging, we ship our own engine bundle | packaging |

**CONFLICT-RISK lines** (anything near the pool copy boundaries or the ptr_guard_in_pool fix): #3945, #3711, #3553,
#2963, #6458, #7384, #7180, #6135. These touch pinned buffers, expert_source copies, park images or the expert cache
itself. Do not take any of them while the XDMA fault is open with 7 events live.

## Bulk skipped without a row

745 - 40 = 705 open and 300 - 6 = 294 closed were skipped by category: inkling/inkling2, hy4, SYCL, Metal,
CUDA sm75/Turing/Blackwell, quant pack tools, benchmarks, docs, packaging/app/TUI/GUI. None reaches our serving lane.

## What this survey could not see

- PR review comments and review verdicts: not fetched beyond bodies (rate budget 60/h). Verdicts are from the diff
  file lists and the PR text.
- `refs/pull/*` count is 3,679 [M ls-remote]; PRs older than 2026-10-17 fell off the 745 list and were not scanned.
- #7091 (lend-reserve opt-out) and #7093 (peer expert budget) stay in the plan's deferred set — no new information.
