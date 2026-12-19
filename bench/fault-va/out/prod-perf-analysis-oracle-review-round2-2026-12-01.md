# Oracle review — prod perf analysis revision 3, round 2 (fast pass) — 2026-12-01

Reviewed: bench/fault-va/out/prod-perf-analysis-2026-12-01.md @ b34d6031a7 (tree matches the commit; git diff empty).
Method: read-only. Each of the 12 round-1 fix items re-verified against the record AND its evidence (elog line numbers, wt-tree code cites); round-1 passes spot-checked only.

## 1. Diff scope

git show b34d6031a7: 1 file, +76/-50, bench/fault-va/out/prod-perf-analysis-2026-12-01.md only — no other records touched. Clean.

## 2. The 12 round-1 fix items — resolution verdicts

| # | round-1 item | verdict | evidence |
|---|---|---|---|
| 1 | era inversion, §4.0 bullet 1 (103,310 = "pre-18:04") | RESOLVED | Now: "sit at lines 17043-17048 ... AFTER the current engine start (18:04:21, line 15946), i.e. they ARE current-boot lines (conv-425 ...) [M, verified by line number]" — inverted correctly, matches my measured 17,043-17,048. |
| 2 | §4 "A" rows relabeled | RESOLVED | The three rows (58,512/64,281/87,420) now labeled B; four genuine era-A rows added — verified exact at elog lines 3421/3725/4049/4351 (37,472=26,845+10,627; 45,575=43,229+2,346; 64,600=59,613+4,987; 79,869=59,613+20,256), all before 15,946, stepping 26,845->43,229->59,613 = exact +16,384. |
| 3 | 142,754 MiB misattribution | RESOLVED | Now: in-window max 123,490 MiB; 142,754 = line 17581, post-record conv-453 (147,658 tokens), excluded; conv-425/426 releases 70,967/73,233 MiB attributed per conversation. Matches my measurements exactly. |
| 4 | frontier-stepping/reset range | RESOLVED | Now cites both eras with line numbers (era A 3421-4351; era B 43,299->59,683->76,067 and 10,531->26,915) and "tail resetting to ~1.3-4.6k". Resets verified: 2,346/4,987 (era A) and 4,041/4,598 (era B). Cosmetic only: the new era-A row at line 4049 shows a 4,987 reset, so ~1.3-5.0k would be exact — a one-word tolerance question, not an error (the range was my own round-1 suggestion). |
| 5 | §7 era definitions | RESOLVED | Era A = lines 1-15,945, era B = 15,946-17,466 at writing, "last engine start in the file" (verified: no engine start after 15,946); post-record parks (conv-453/454/455: 147,658/149,794/152,017 tokens, 5,184.6/5,556.1/6,411 ms — all verified at lines 17581/17600/17619) marked POST-RECORD, "cited nowhere as window evidence" — checked, true. |
| 6 | 122-273 tok/s | RESOLVED | 120-271 in both §1 and §5 #1. Matches measured 120.2-270.6. |
| 7 | "138 lines" pattern | RESOLVED | Restated as 69 streamed + 69 parked-to-disk pairs; wider pattern parked/disk-park/restored = 222 lines in the window (incl. 69 skipped + 12 restored). All counts re-verified in round 1 (69/69/69/12, 222). |
| 8 | streamed-set arithmetic | RESOLVED | §2 row now: 9,493 eligible (boot's own line, elog 16019; 11,149 VRAM- + 3,934 helper-resident excluded), pin 7,879 = 83%, v1's 13,427 error named. #7's gain cell re-derived honestly: fill saturates the cap today; +4 GiB pins ~all 9,493; gain bounded by the streamed set's unmeasured share of the 404.6 GiB miss stream; v1's "+8-12%" over-count acknowledged. Arithmetic closes (7,879/9,493 = 83%; 9,493 pairs ~ 18.2 GiB < ~18.9 GiB cap at 40,960). |
| 9 | drifted code cites | RESOLVED | §7 re-anchored to the wt tree: read_windows_pl 20781 + gate 20870 (verified), refill 20989-21102 (verified block), windows_ok 20744 + CKPT_REREAD 20521/20565 (verified), prefill.cpp 2074-2086 (verified), read_once.hpp explicitly marked MAIN-tree-only (verified: absent from wt). §2/§4.1 anchors updated to match. |
| 10 | gate55 quote | RESOLVED | Now quotes the actual verdict: "not the knob (N's 28.9 does not reproduce 32.9); mechanism UNKNOWN, not established as 'state'" + the opposite-sign evidence + "unexplained outlier". Verbatim from gate55-2026-11-29.md. |
| 11 | (optional) SPLIT_OVERLAP family data | TAKEN, RESOLVED | #4 now cites MULTI_GPU.md:155 ("Helps AMD; no gain on NVIDIA" — this box is AMD gfx906) and :292-293 (2x RX 7900 XTX code 53->70.1, prose 45->55.9; 2x RTX A4000 +0.3/+2.1/-0.3 in noise). Both doc lines verified in round 1. |
| 12 | (optional) U8 [S] bounds | TAKEN, RESOLVED | #1 cost cell + U8 now carry the code's own bounds: ~118 MB (generate.cpp:404 — verified, the CKPT_POOL_READY comment; :1283 — verified, the --prompt-cache help text) and ~40 ms page faults per fresh 118 MB vector (:15256 — verified). "Still unmeasured on this tuple" retained, correctly. |

## 3. New claims added by the fix round (verified, not just changed)

- §4.1's mount-vs-publish argument: "conv-393's first request reuses 26,915 ... its tail reset 17,762 -> 4,041 — even though the published file covers 29,740 ... the mount is the checkpoint, not the publish". Verified exact: line 16400 (30,956 = 26,915 + 4,041), park-skip line 16384 names 29,740, conv-393 park at 16399 (31,488 tokens). This strengthens the reworked #1's core claim with a clean single-turn proof. Correct.
- "the same [drafter-cold] line class exists pre-18:04 (e.g. line 3406)" — verified: line 3406 is the 26,845 draft-miss line.
- §4.0's "conv-425, an idle park at ~21:01" — soft timestamp inferred from line position (17,043 inside the 18:04->21:01 window); park lines carry no timestamps, so unverifiable exactly, but consistent. Acceptable.

## 4. Re-affirmations (round-1 passes, spot-checked)

- Reworked #1: the 11-turn 10,531-pinned series and all §4 B rows unchanged and previously verified line-by-line; knob cites (1114/1349, take decision 15917-15957) unchanged, verified.
- History layer: §0 rows unchanged except the gate55 fix; DF/T/S/upstream/CHAMPION/readknob/ramplus2/memknob/coldfill citations and tags stand as verified in round 1.
- GATES G4/G5 [M] totals (576.5 tok/s, hit 267.3 / miss 404.6 GiB, 1.62 GiB/s, fill 7,879 pairs) unchanged, verified.
- Engine-elog-vs-launcher split: unchanged, verified (0 park/prompt lines in the launcher log); §7 wording now says "park/prompt" — even more precise.

## 5. Fix list

Empty.

## 6. Overall verdict

APPROVED. All 12 round-1 items resolved correctly (era labels now match the line numbers, the streamed-set arithmetic closes, every re-anchored cite resolves in the named tree, the two optional enrichments are accurate). The fix round's one genuinely new evidentiary claim (mount-vs-publish, lines 16384/16399/16400) verifies exactly and strengthens the record. Two cosmetic observations for the parent only, no action required: (a) "~1.3-4.6k" reset range vs the 4,987 reset at line 4049 — ~1.3-5.0k would be exact; (b) §7's "~17,950 lines" has drifted again (file now 18,069, live) — the load-bearing post-record statement stays true.
