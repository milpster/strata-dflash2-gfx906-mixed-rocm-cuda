# README oracle review round 1 — 2026-12-01

Scope: README.md at commit 4e408fd784 ("public at-a-glance rewrite"). Read-only review; record only.
Reviewed against the operator's three goals: at-a-glance for a first-time public reader; exactly one
rig reference; What's new / How it performs / Who it's for present, scannable, honest.

## 1. Verdict per checklist item

| Item | Verdict | Evidence |
| --- | --- | --- |
| A. At-a-glance quality | PASS | README.md:1-33: lockup, tagline "Run powerful AI on your own computer", pitch paragraph (21-23), four-part table app/Terminal/server/engine (25-31), MIT note, screenshot — one screen. "What's new" README.md:34-59: 7 bullets, each one bolded lead line + one link, scannable. |
| B. Fact accuracy | PASS | Every table number matches its cited doc (evidence below). No unverifiable claim found. |
| C. One-reference rule | PASS | "Radeon VII" count = 1 (README.md:98, tail of "How it performs", links MIXED_GPU_HELPER.md). Leak sweep (champion, pin/pinned, fork, upstream, fault-window, gfx906, xnack, ROCm flags, worktree names, 240k, XDMA, helper-ipc, rpcw, spill40): zero hits. "fault" matches were only "by default"; "window" matches only the desktop-app word. |
| D. Repo docs style | PASS | Plain words, short sentences, non-technical reader first ("A token is about three quarters of a word", README.md:62, matches MODELS.md History). Every number names machine + model (+ engine). Only unmeasured adjective is the tagline's "powerful" (acceptable tagline, not a perf claim). |
| E. Links and anchors | PASS | All 34 relative targets exist in tree (checked each). Anchors verified: MODELS.md#pick-by-memory/#deepseek-v41-flash/#qwen36-35b-a3b; DETAILS.md#how-it-works (:1352), #images-vision (:982), #the-web-page-chat-images-monitor-about (:812), #using-it (:421); TERMINAL_LAUNCH.md#connect-your-apps-strata-connect (:182); INSTALL.md#the-app/#what-you-need; HOW_IT_WORKS.md#credits. #how-does-it-work anchor kept; docs/HOW_IT_WORKS.md:5 links back to ../README.md#how-does-it-work. |
| F. Honest not-re-measured caveats | PASS | README.md:66-68 "engine 0.1.26, Q2_0 row 0.1.36 - newer engines are faster ... not re-measured in full" (matches MODELS.md History intro verbatim in intent). :83 "ISTA-DAS 2.00 bpw, Strata 0.2.4, before the Faster/Full quality choice" (matches MODELS.md). :94 "UD-Q4_K_XL, decode only". :99 "no end-to-end speedup yet" (MIXED_GPU_HELPER.md:4-6, :141, :227). |

B evidence (spot-checks, all verified against the tree):

| README claim (line) | Source | Match |
| --- | --- | --- |
| Qwen3.8 table 94/79/62/53/55 + 2,650/2,090/1,750/1,620/2,180 (70-76) | MODELS.md History, RTX 5070 table | exact |
| Qwen3.8 table RX 9070 XT 60/52/44 + 1,160/1,110/1,420 (70-76) | MODELS.md History, RX 9070 XT table | exact |
| PCs: Ryzen 5 7600 64 GB; Ryzen 9 3900X 47 GB Linux (78) | MODELS.md History headers | exact |
| ~700 experts per extra GB (79) | HOW_IT_WORKS.md "every extra GB holds ~700 more experts" | exact |
| DeepSeek table 5 tok/s code / 231; 6-9 / ~103; 31, 55-69 DSpark / ~360, 557 at 32K (85-91) | MODELS.md DeepSeek "Measured on" table | exact |
| Qwen3.6 117.8 (R9700 32 GB), 59.7 (RTX 3060 hybrid) (94) | MODELS.md Qwen3.6; QWEN36.md | exact |
| 239/257/274 GB ISTA-DAS sizes; 12 GB card; 46 GB RAM; Faster/Full; 8K default; 1M not tested past 256K; RTX 30/40/50 Win+Linux, R9700 Linux, Ryzen AI Max Windows, Apple 64 GB+ text only (37-41) | MODELS.md DeepSeek section; release-notes-0.2.7.md | exact |
| Vision: ~3 s per 300-token picture on 8 cores under 24 GB; 0.1-0.5 s on card; --vision off (43-44) | DETAILS.md:990 (exact phrase); MODELS.md Pictures (0.1 to 0.5 s) | exact |
| Qwen3.6: 35B/3B active, 32-52 GB RAM, pictures, parallel (45-46) | MODELS.md Qwen3.6 | exact |
| 46.2->53.1 story, 45.7->62.5 code (RTX 3060 IQ3_XXS, five paired runs); R9700 IQ3_S 32K 64.9->85.1 (47-49) | release-notes-0.2.7.md | exact |
| Main/Helper/Off roles; A4000 32K first word 27.7 s vs 141.8 s (51-53) | MULTI_GPU.md:12,43,49-51; release-notes-0.2.7.md | exact |
| strata connect list incl. pi.dev (54-56) | TERMINAL_LAUNCH.md:184 ("pi"); pi.dev confirmed docs/AI_REFERENCE.md:111, MEDIA_KIT.md:21 | ok |
| Chat page: search, edit, rewind, branch, LaTeX, sandboxed HTML/SVG preview (57-59) | release-notes-0.2.7.md web chat section | exact |
| Helper rig: 1,972 correct rows / six samples / no timeouts / no fallbacks / no end-to-end speedup (97-100) | MIXED_GPU_HELPER.md:4, :227, :141; rig "two Radeon VII + RTX 3080" matches :213-214, :376 | ok ("correct" vs doc "validated") |
| Supported hardware line (110-112) | INSTALL.md What-you-need; OLDER_GPUS.md (RTX 20); MAC.md (M1 or newer); AMD_HIP.md:4 (RX 7000/9000/R9700); DGX_SPARK_LINUX.md | exact |
| Installer names Strata-<version>-...; no engine in Win/Linux installers; Mac keeps Metal engine (120-124) | INSTALL.md The app (AGENTS.md same) | ok, no version stated anywhere |
| Provider order ISTA-DASLab -> Unsloth -> Gyro (memory-saving, slower); preselect caveat (150-152) | MODELS.md Quick start provider order | exact |
| RAM table 32/48/64/96+ (154-158) | MODELS.md Pick by memory | exact |
| 24,576 experts, 10 per word, 1.6-1.8x, 8,192-token chunks, only-new follow-ups (166-172) | HOW_IT_WORKS.md | exact |
| Server default http://127.0.0.1:8080 (28) | DETAILS.md:28, :423 | exact |
| strata bench run (93-94) | COMMUNITY_BENCHMARKS.md:6 | exact |
| MIT (32) | LICENSE; HOW_IT_WORKS.md License | ok |

Sponsor links (README.md:199-201) carried over unchanged from the pre-rewrite README (git show
4e408fd784^:README.md lines 286-287) — not invented by the rewrite.

## 2. Fix list for the deepseek lane

EMPTY — no required fixes. No fact error, no leak, no broken link, no misleading caveat found.

## 3. Non-blocking notes (for the next round, not fixes)

| Note | Detail |
| --- | --- |
| Rig shorthand | README.md:98 says "RTX 3080"; MIXED_GPU_HELPER.md:214 says "RTX 3080 Laptop" but :376 itself uses "RTX 3080". Either form is consistent with the doc's own usage; "Laptop" would be the more precise one-word change if desired. |
| Stale translations | README.zh-CN/ja/de/fr/es/pt-BR/pl.md last touched by 54828c7efb (supporters update), not by 4e408fd784 — they still carry the pre-rewrite structure. Already flagged by the rewrite; correct to leave for a dedicated pass. |
| Provenance versions | "Strata 0.2.4" / "engine 0.1.26, 0.1.36" (66, 83) are measurement provenance, not current-version claims — keep; this is the AGENTS.md style (measured numbers say what they were measured on). The rewrite's "no version numbers" claim holds for current-version claims; 0.2.7 appears only inside a filename link. |

## 4. Rewrite self-description check

217 lines (wc -l = 217), 166 insertions / 250 deletions (git show --stat 4e408fd784), 301 lines before
(217 + 250 - 166) — all as claimed. 7 What's-new one-liners, one rig reference at the tail of How it
performs, links MIXED_GPU_HELPER.md and COMMUNITY_BENCHMARKS.md (the latter one sentence earlier, :93-94),
no current-version number, #how-does-it-work anchor kept, translations stale — all as claimed.

## Overall verdict

**APPROVED**
