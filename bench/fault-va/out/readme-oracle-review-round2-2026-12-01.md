# README oracle review round 2 — 2026-12-01

Scope: README.md at adcd63e55c ("fork-first page", 123 lines). Read-only review + this record; no README
edits, no builds/boots/:8009, no push. Reviewed against the operator's three directives: the fork is the
page's subject; only fork cares (relation to upstream, does better, does not yet, who for); at a glance,
lists, tables, facts, prose only when needed.

## 1. Verdict per checklist item

| Item | Verdict | Evidence |
| --- | --- | --- |
| A. Fork story at a glance | PASS | First screen = 5-row "What this fork is, in one table" (README:7-14): upstream one row, fork adds one row, base `54828c7efb`, runs-on, maturity with "no end-to-end speedup measured yet". Then dedicated sections: Fork vs upstream (17-25), How it relates to upstream (29-35), How it performs (37-51, fork's own numbers), Who it's for (56-64) + redirect "upstream Strata is the shorter road" (:64). The fork is the subject, upstream the reference frame; does-better (the vs table) and does-not-yet (:53-54, :50, :14) are both explicit. Round-1 genericization fixed. |
| B. Fact accuracy | NEEDS-FIXES (2 wording imprecisions, same table) | Fork-delta claims verified below; all six performance numbers found in-tree; two cells in the vs-upstream table do not hold as written (fix list). |
| C. Rig references | PASS | 4 'Radeon VII' hits: :13 Runs-on (hardware class = audience), :24 gfx906 row gloss, :41 the rig label — the single performance-provenance mention, carrying 62 GiB + 262,144 ctx, :60 who-it's-for. None reads as ops history (no GUAM/lanes/supervisors/xnack); :41 is the only measurement label. :24's "(Radeon VII)" is the sole trim candidate — cosmetic, duplicates :13. |
| D. Style | PASS | 9 tables; prose total = 2-line "What it does not do yet" (:53-54), 1-line opt-in note (:27), 1-line redirect (:64). No essay sections; every claim is a row or a link. |
| E. Links + anchors | PASS | 17/17 relative targets exist (MIXED_GPU_HELPER, DFLASH2_INCO/DFLASH2, DETAILS, MODELS, INSTALL, COMMUNITY_BENCHMARKS, CONTRIBUTING, AGENTS, AI_REFERENCE/AI_SETUP/MEDIA_KIT, SAFETY, LICENSE, HOW_IT_WORKS, conversation_disk_cache.cpp, dflash_runtime.cpp, RESULTS-relief-fix.md). Anchors resolve: MIXED_GPU_HELPER#two-channels-opt-in (:109), #start-it-by-hand-stop-it-by-hand (:37); DETAILS#conversation-cache (:713), #how-it-works (:1352); MODELS#speed-on-your-own-pc (:306); HOW_IT_WORKS#credits (:60). docs/HOW_IT_WORKS.md:6 links back ../README.md#how-does-it-work; README "## How does it work" (:66) yields that anchor. |
| F. Honesty | PASS | :50 states "34.68 tokens/s without the helper against 33.40 with it: no speedup yet" — exact numbers and direction, no spin (docs/MIXED_GPU_HELPER.md:6-7). :14 maturity admits no measured speedup; :53-54 "adds card capacity and a second compute path, not speed. It is a prototype: one rig, opt-in, NVIDIA-only"; :64 sends non-AMD users upstream. No claim contradicts its number. |

B evidence — fork-delta spot-checks (base 54828c7efb, upstream tip 8db8753d5 = origin/main):

| Claim | Verdict | Evidence |
| --- | --- | --- |
| Base = 54828c7efb, 6 Nov 2026, tail of the 0.2.11 line | ok | Commit exists, dated 2026-11-06; AGENTS.md at base: "Version 0.2.11, engine 0.1.57"; first upstream commit after base (adf4458724) already says 0.2.22. |
| Upstream today: restructured tree (app/ engine/ terminal/) | ok | ls-tree origin/main: app/, engine/, terminal/ + docs; tip commit "release prep 0.1.71". |
| Expert helper fork-only | ok (count imprecise) | 0 files at base and at upstream's tip (both spellings). At HEAD: hyphen `expert-helper` = 9, all run/+bench/ binary pins `strata-expert-helper-patient`; underscore `expert_helper` = 15 source/test files (4 include, 3 src, 7 tests/core, 1 tests/terminal). README:20's "15 here" is the underscore count — fix 1. |
| Disk-cache tier fork-only | ok | 0 `conversation_disk_cache` at base and at upstream's tip; 4 here (hpp, cpp, test, tools check). Upstream's session-files restore (DETAILS:778-802) is a different, older feature — the row does not conflate them. |
| DFlash2: upstream "CUDA only", fork HIP-side | PARTLY WRONG | `dflash_inco` is fork-only (0 at base and tip; include/strata/kernels/dflash_inco.hpp + src/kernels/cuda/dflash_inco.cu here; DFLASH2_INCO.md: "the gfx906 HIP port is COMPILED"). But upstream is not CUDA-only: base ships sycl/src/kernels/cuda/dflash2.dp.cpp and tip has its own HIP-side DFlash2 in the inkling2 tree (engine/src/inkling2/hip/ink_hip_df2.hip.h). Fix 2. |
| gfx906 guards fork-only | ok | vram_guard/swapin_depth/finite_rows/read_once.hpp exist here, 0 at base. |
| port-0218: builds, lane+default test pairs pass devices-hidden, never booted | ok (consistent) | Branch exists (tip db5bc3ab10); PORT-NOTES.md on it: "lane suite, devices hidden — 47 cases, 100% passed, 0 failed" and "the box hides its devices"; PLAN-UPSTREAM-0218.md:54: "no boots and no GPU work until Phase 4, and only in an operator-approved window" — no boot record exists for the port tree. Negative claim, consistent with records. |
| Upstream fixes ported after measurement | ok | Branch fixer/upstream-ports-20261130; bench/fault-va/out/upstream-ports-window-20261201/ (GATES.md, VERDICT.md: candidate 6e2b48f4, G0-G5 pass table). |
| Serve robustness downgraded to cache + metrics | ok | DRAIN_TIMEOUT 4→4 and undeclared 3→3 identical at base and HEAD in serve/server.py — the lane's finding holds; README claims only the disk cache (:20) and the 138-request metrics row (:49), no drain hardening. Downgrade is real and correct. |

B evidence — performance rows, all six sourced (unverifiable-cut rule satisfied; nothing invented):

| README row | Record | Match |
| --- | --- | --- |
| :46 239,663-token prompt, 814.6 s, 294.2 tok/s, 0 non-finite, answered | CHAMPION.md:313 ("pass, 814.6 s at 294.2 tok/s"), :336 ("0 non-finite") | exact |
| :47 240,158 reused + 18 read in 393 ms | journal/pool-admission-fix-2026-11-21.md:853 ("240,158 reused + 18 read in 393 ms") | exact |
| :48 239,641 from disk in 32.7 s | journal/pool-admission-fix-2026-11-21.md:878 ("restored 239,641 tokens from disk (checkpoint) in 32,681 ms"), :886 | exact |
| :49 138 requests, largest 100,291, timeouts=0 fallbacks=0 | CHAMPION.md:337; journal/pool-admission-fix-2026-11-21.md:431 (prompt 100291) | exact |
| :50 1,972 rows, 0 timeouts/fallbacks, 34.68 vs 33.40 | docs/MIXED_GPU_HELPER.md:4, :6-7, :227, :236 (OFF 34.683333 / ON 33.400000) | exact |
| :51 4,116/4,116 pairs, 6.24 GiB | bench/ab-v0210/out/RESULTS-relief-fix.md:22 (linked at :25) | exact |

## 2. Fix list for the deepseek lane

1. README:20 (Fork vs upstream, expert-helper row, "Where" cell): "0 files named `expert-helper` at the base and at upstream's tip, 15 here" — the hyphen spelling matches 9 tracked files at HEAD, all run/+bench/ binary pins; 15 is the `expert_helper` (underscore) source count. Required: name the underscore spelling, e.g. "0 `expert_helper` files at the base and at upstream's tip, 15 here" (the 0/0 part is correct for both spellings; keep it).
2. README:23 (Fork vs upstream, DFlash2 row, "Upstream" cell): "CUDA only" understates upstream — the base also ships a SYCL dflash2 (sycl/src/kernels/cuda/dflash2.dp.cpp) and upstream's tip has its own HIP-side DFlash2 in the inkling2 tree (engine/src/inkling2/hip/ink_hip_df2.hip.h). Required: change the cell to "CUDA and SYCL" (the fork cell stands: `dflash_inco` is 0 at base and tip), or scope the cell to the fork's base commit.

## 3. Non-blocking notes

| Note | Detail |
| --- | --- |
| Rig gloss :24 | "(Radeon VII)" duplicates :13's card-class line; trim only if the operator wants 3 mentions instead of 4. No information lost either way. |
| Performance rows lack links | 5 of 6 rows cite no source; all six are recorded in-tree (table above). Linking journal/ or CHAMPION.md from the public README is an operator style call — those records carry lane/ops context; the relief row's link (:25) is the existing precedent. |
| DFlash2_INCO status | The doc claims compile + CPU tests only, nothing GPU; README:23 claims the drafter exists, not measured speed — consistent, no overclaim. |

## 4. Overall verdict

NEEDS-FIXES — 2 one-cell wording fixes (README:20, :23) in the load-bearing comparison table, so the page
is checkable as written. No story, structure, style, link or honesty blockers; every number is sourced
in-tree and the no-speedup admissions are plain.
