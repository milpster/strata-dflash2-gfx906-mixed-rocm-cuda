# README oracle review round 3 — 2026-12-01 (fast pass)

Scope: the 2 one-cell fixes from round 2, applied in commit 45b2ac8800 ("[Docs] README: oracle round-2 fixes", 2 insertions/2 deletions, README.md only). Read-only re-review + this record; no README edits, no builds/boots/:8009, no push, light shell only. Verdict is about the 2 fixes; anything new is a note, not a silent fix.

## 1. The 2 round-2 fixes

| # | Round-2 fix | Verdict | Evidence |
| --- | --- | --- | --- |
| 1 | README:20 — helper count cell: name the underscore spelling, keep the 0/0 part | RESOLVED | Cell now reads "grep `expert_helper` over the whole tree: 15 files here, 0 at the base and 0 at upstream's tip". Counts re-run: `git ls-files | grep expert_helper` = 15 at HEAD (4 include, 3 src, 7 tests/core, 1 tests/terminal — matches round-2's file list); `git ls-tree -r 54828c7efb / 8db8753d5 | grep expert_helper` = 0 and 0 (also 0 under content grep at both refs). Hyphen-vs-underscore ambiguity from round 2 is gone: the number is now attached to the spelling it belongs to. |
| 2 | README:23 — upstream DFlash2 cell: not "CUDA only" | RESOLVED | Cell now reads "CUDA, a SYCL port in the base, an Inkling2 HIP path at the tip". Verified true at both refs: base 54828c7efb ships sycl/src/kernels/cuda/dflash2.dp.cpp (+ sycl dflash2 core/kernels) and CUDA src/kernels/cuda/dflash2.cu; tip 8db8753d5 has engine/src/inkling2/hip/ink_hip_df2.hip.h (a HIP-side DFlash2). Fork cell still stands: dflash_inco = 0 files at base and tip; here include/strata/kernels/dflash_inco.hpp, src/kernels/cuda/dflash_inco.cu, src/core/dflash_runtime.cpp. All three legs of the new wording are checkable as written. |

## 2. Diff-scope check

git show 45b2ac8800: 1 file, +2/-2, README.md only. The two hunks touch exactly the two "Where"/"Upstream" cells of the expert-helper row (line 20) and the DFlash2 row (line 23); no other line, table or file changed. No drive-by edits.

## 3. Round-2 passes re-affirmed (spot-check only)

| Spot-check | Result |
| --- | --- |
| Story structure | PASS — first screen is still the 5-row "What this fork is, in one table" (README:7-14) with base/runs-on/maturity, then Fork vs upstream (:17-25), How it relates (:29-35), How it performs, redirect. Fork stays the subject. |
| Honesty row | PASS — README:14 maturity unchanged: "no end-to-end speedup measured yet"; the :50 row's 34.68-vs-33.40 direction claim untouched by the diff. |
| One link + anchor | PASS — docs/MIXED_GPU_HELPER.md exists; its "## Two channels (opt-in)" heading (line 109) yields the #two-channels-opt-in anchor README:21 links. |

## 4. Fix list

Empty — both round-2 items resolved correctly; nothing new rises to a fix.

## 5. Notes for the parent (non-blocking)

| Note | Detail |
| --- | --- |
| README:20 "grep over the whole tree" | The 15 is the file-NAME grep (`git ls-files | grep expert_helper`), which is how round 2 counted it. A content grep (`git grep -l expert_helper`) over the whole tree matches 582 files (bench 449, tools 18, tests 13, run 12, journal 9, configs...). The 0/0 at base and tip holds under both readings, so the claim is true either way; "files here" + the number 15 only matches the name reading. Optional wording: "15 files named expert_helper here". No action needed for this verdict. |

## 6. Overall verdict

APPROVED — the 2 fixes are correct and nothing else moved; the round-2 passes stand.
