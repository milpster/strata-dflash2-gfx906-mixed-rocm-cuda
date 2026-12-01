# Oracle review round 1 — helper PP + TG viability plan — 2026-12-01

Input: bench/fault-va/out/helper-pp-tg-viability-plan-2026-12-01.md (205 lines, commit 61e35c6576).
Scope: read-only verification of the plan's claims against the champion config, JOURNAL.md, the wt-tree
code, docs/MIXED_GPU_HELPER.md, and the two sibling records. No edits to the plan, no builds, no boots.

## Section verdicts

| section | verdict | basis |
|---|---|---|
| A — premise correction | PASS | Champion config verified: STRATA_PREFILL_HELPER=1 in env, expert_helper_socket2 wired (prod-iq3xxs-ud-mixed2.sock), slots 4600, --expert-helper-ram-relief args present. D/E arms exist verbatim: JOURNAL.md:207-215 — 80k infill B 444.9 (tier on) / D 483.0 (+38 prompt tier) / E 541.6 (+97 tap), fresh-18233 B 305.7 / D 306.7; the v0.2.10-era caveat is the journal's own (line 142: merged v0.2.10). MIXED_GPU_HELPER.md:8/:19 ("Prompt prefill is not offloaded") is STALE — it is the doc's 2026-10-28 status header, and the doc's OWN socket2 section (:129-137) documents the M2 prompt tier. What settles it: the config + the code (generate.cpp:12858 arm, prefill.cpp:5384 claim, wt tree) + the doc's own :129-137. The 2026-11-03 "prompt tier OFF for prod" decision (JOURNAL:142) was superseded by the V5 promotion (JOURNAL:850-852, 2026-11-04 21:35, relief + W1a + W1b) — exactly the plan's ram-relief narrative. |
| B — TG claims | PASS | The refusal line "--pipeline-windows>=2 is excluded (two decode stages, one channel)" is at generate.cpp:5297 in the wt tree @ dcc35064f4 — the exact tree and commit the plan declares (wt HEAD verified = dcc35064f4; last commit touching generate.cpp = 7f68dd9db7, the ancestor). VERBATIM match. IMPORTANT CORRECTION TO THE PARENT: the parent's "5228, not 5297 — a cite drift" finding is a TREE MIX-UP — 5228 is the MAIN tree (/mnt/srcds/Strata/src/program/generate.cpp:5228); the plan's 5297 is correct for its declared tree. No drift. The +36% source exists: JOURNAL.md:93 (2026-10-23, #3173, 49.2->66.9 tok/s, 2x MI50, 0.1.43.1-class, no helper). Host-serialization and cache-hit facts match the approved perf-analysis §3 exactly: 100-184 ms/window, 21-24 ms GPU-reach, jobs 19.5-79.0 ms, cache 86.0-96.9%, helper +8.6-16.5%. Note (no contradiction): the perf-analysis cites the refusal at generate.cpp:1481-1484 — that is the HELP TEXT; the plan's 5297 is the enforcement (more precise, same tree). |
| C — staged ladder actionable | PASS | Load-bearing cites verified in the wt tree: expert_helper_protocol.hpp (kBeginPB/kRowsPB :140-141, kFeatureQ8K :87, kMaxRowsPerLayer 8192 :80, kMaxTok=8 :64); prefill.cpp:1341 (M2 members), :5384 (claim), :5463 (DEEP_TOK), :5608 (send), :6848 (reply/fallback), :1358/:3626 (M6 PIPE lane); generate.cpp:12858, :12010 (SOURCE), :23864 (decode timing), :10106 (fill request), :24589 (arm); remote_experts.cpp:455 (channel B); expert_helper_socket.cpp:214 (select_prompt_rows), :42-49 (claim batch); pool_expert_store.cpp:117-136 (read ring, STRATA_POOL_READ_WINDOW clamp 1..32); expert_helper_candidates.cpp exists. Q8_K default OFF confirmed (remote_experts.cpp:562). Every stage has a leg + a gate; falsifiers F1-F6 are stated up front and each kills the stage it governs. |
| D — lever #5 absorption | PASS | The opt program's lever 1 IS "#5 the pipeline-windows x helper exclusion lift" (the perf analysis's proposal #5); the plan's stage 4 = the same lever, same leg ladder (offline parity + fault legs on a trial pin first, then soaks), same 160 MiB cache cost, EXTENDED with the helper-coexistence design. No contradiction with the program record (its 0a/0b = the plan's stage 1a/1b, as the plan states; its lever 2 = the plan's stage 5, both gated on 0b/1b). One cross-numbering slip, see fix 1. |
| E — style | PASS | Tables-first throughout, [M]/[S] on every claim, file:line on every code claim. All cites checked resolve; the one "known drift" (5297) is NOT a drift (see B). Two minor wording/strengthening items below, neither a factual error. |

## FIX LIST (advisory — none block execution)

1. Line 66, section 2.2 option (A): "lever #5 of the opt program" is a cross-numbering slip — the OPT
   PROGRAM numbers it lever 1 (the program's own row 1 reads "#5 the pipeline-windows x helper exclusion
   lift", where #5 refers to the PERF ANALYSIS's proposal numbering). Stage 4 (line 140) already uses
   "the opt program's lever #1" correctly. Reword line 66 to "the opt program's lever 1 (the perf
   analysis's proposal #5)" so the implementer cross-referencing the program record lands on the same row.
2. (optional, strengthens A) Section 0 should name MIXED_GPU_HELPER.md:8/:19 as STALE status lines
   (2026-10-28 era) superseded by the doc's own socket2 section (:129-137) — the premise correction's
   whole tension with the doc deserves the explicit callout; the doc itself eventually needs the update
   (a docs lane, outside this plan).
3. (optional, strengthens stage 2) Stage 2's design should name STRATA_PREFILL_HELPER_SOURCE
   (generate.cpp:12010-12027, default off — "take a blob a helper's VRAM cache already holds from that
   cache instead of reading the files") as the existing in-tree precedent for blob-from-helper-VRAM
   supply; the plan cites it in sources (:204) but stage 2's design text does not use it. It is the
   natural seam 2b builds on.

## Overall verdict

APPROVED. The premise correction, the measured numbers, the code cites (verified at the declared
tree/commit), the falsifiers and the lever absorption all check out. The three fix-list items are
advisory; none changes a decision, gate, leg or file target. The parent's 5297->5228 drift flag is
reversed: 5297 is correct for the plan's declared tree (5228 is the main tree).

Sources of this review: prod-config-champion-20261201-ports.json (env + sockets + slots);
JOURNAL.md:93, :142, :207-215, :850-852; /mnt/srcds/Strata-wt-helper-ipc @ dcc35064f4 (generate.cpp:5297,
:12858, :12010, :23864, :10106, :24589, :1481-1484 help text; prefill.cpp:1341, :5384, :5463, :5608, :6848,
:1358, :3626; remote_experts.cpp:455, :562; expert_helper_socket.cpp:42-49, :214; expert_helper_protocol.hpp
:64, :80, :87, :140-141; pool_expert_store.cpp:117-136; expert_helper_candidates.cpp);
/mnt/srcds/Strata/src/program/generate.cpp:5228 (main tree, for the 5228/5297 reconciliation);
docs/MIXED_GPU_HELPER.md:8, :19, :129-137; docs/MULTI_GPU.md:186-194;
bench/fault-va/out/prod-perf-analysis-2026-12-01.md (rev 3); bench/fault-va/out/engine-code-optimization-program-2026-12-01.md.
