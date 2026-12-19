# AUDIT - remedy record repair aa154ab633 (narrow re-audit, rule 24 iteration)

Scope: judge ONLY the repair commit. Launcher edits, fill preservation, md5 cascade and append-only
evidence were verified in AUDIT-remedy-record-20261208.md and are not re-litigated. Read-only, CPU
only: no GPU, no boot, no :8009 touch, no signal, no prod state write, no commit. Read 2026-12-08
23:16-23:26. Paths relative to /mnt/srcds/Strata. aa154ab633 parent 0cf6d47868, ancestor of HEAD
0e314705db. Two files: CHAMPION.md +13/-8, journal +4.

## Verdicts

| # | Check | Verdict |
|---|---|---|
| 1 | Defect 1 fixed honestly (launcher changed 12-08 22:38; correction appended, not deleted) | CONFIRMED |
| 2 | Defect 2 fixed (0191ae56eb's real content stated; overlap labelled duplication) | CONFIRMED, one surviving sentence flagged |
| 3 | Defect 3 fixed (table whole, note after last row, :412 marked, no fact changed) | CONFIRMED |
| 4 | Line-number refs handled; no other stale CHAMPION.md:<n> pointer | CONFIRMED |
| 5 | Append-only and integrity | CONFIRMED |
| 6 | Scope exactly two files | CONFIRMED |
| 7 | Residual conclusions (gate / cure / future header) | residual pre-existing only |

## 1 Defect 1 - CONFIRMED

| Test | Evidence |
|---|---|
| (a) new entry states the change | journal:3670: "The live launcher launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh WAS changed on 2026-12-08 by commit f240f40250" |
| commit fact | `git log -1 f240f40250` = 2026-12-08 22:38:32 +0100; `--stat` lists the launcher 3+/3- (6 lines); file mtime 2026-12-08 22:35:12 (stat) |
| edits are comments only | `git show f240f40250 -- launch-prod-...mixed.sh`: all three added lines begin `#`; no executable line |
| (b) correction appended, history kept | journal prefix 016da9f6... byte-identical (cmp); the false sentence still stands at :3662, :3667 and operator-report:850; :3670 says "corrected by this entry, not rewritten" |
| (c) no new false statement | 600 s last set by 8ffdf01c74 on 2026-11-08 (`git log -L --stall-timeout`); the last behaviour-changing commit is 8ecde5d937 (2026-12-07 21:34:07, BIN and CONFIG defaults repointed); ad12260279 (21:34:43) changed only trailing comments. So "behaviour unchanged since 2026-12-07 21:34" is literally true, and "the 600 s setting predates the fix" is true |

Precision of "only its BEHAVIOUR is unchanged": **precise enough**. The entry defines behaviour with
"(the edits are comments only)" and names the counter-fact ("not the file", "the file itself was
re-touched today"). This covers the one thing a future reader could otherwise get wrong - the
launcher's file identity, and with it the md5 pin (driver :32 and fire :164 both pin 2671f06a, which
is the current file; `md5sum` matches). The word behaviour is not formally defined, but nothing in
the sentence can be read as "the file is the same" - the opposite is stated. Not misleading.

## 2 Defect 2 - CONFIRMED, one survivor flagged

`git show 0191ae56eb`: journal +6 and operator report +10 lines (16 total). Contents:

| Claimed to be "only the run start times" | Actually present at |
|---|---|
| verdict "RECORD CORRECTIONS: REJECTED" | journal:3658, report:838+ |
| remedy description + both shas | journal:3659 |
| md5 cascade f337591f/07f60466 -> a31fcb2f/cd95874d | journal:3660 |
| CHAMPION.md:412 finding | journal:3661 |
| all three qualifiers (a)(b)(c) | journal:3662, report table :845-850 |
| four run start times | journal:3663 |

The 22:3x entry therefore carried all five items; "carried only the run start times" was false.
:3671 now states the split explicitly and labels the overlap "the overlap is duplication" while
keeping "neither supersedes the other". Defect fixed.

| Residual wording | Assessment |
|---|---|
| journal:3664 still says "carried only the run start times, so this one carries the run-level evidence" | **Survives verbatim** and is read ~5 lines before its rebuttal. Append-only convention makes this acceptable (same pattern as :3636 -> :3647), but :3671 does not anchor the rebuttal to line 3664 or commit f44ede214f in that sentence - it says only "the consolidated entry". A reader is told it is FALSE and given the true split, so no wrong conclusion survives; locator could be tighter |
| :3671 "a roughly 80% near-duplicate of all that" | Overstates: entry 2 omits entry 1's md5 cascade and the CHAMPION detail (prior audit section 5). The estimate is loose, not directional: :3671 immediately says which entry holds which content and is correct there |

No remaining sentence in either entry can now be read as "entry 1 was nearly empty" once :3671 is
read; :3664 can only be read that way if the reader stops before it.

## 3 Defect 3 - CONFIRMED

| Test | Evidence |
|---|---|
| six rows contiguous | CHAMPION.md:409-410 header, 411-416 the six rows ("Prod launcher", "Prod config", "240k test config", "Bisect point", "Pack", "Helper shard"), no blank line inside |
| note after last row | :417 blank, :418-424 note, :425 blank, :426 "## 2026-11-21: the 240k regression" - note is outside the table and separated from the next section |
| :412 carries the marking | "... tuple B (engine 5a699be1, budget 36,864) - **2026-11-21 snapshot value, superseded; see the note below this table**" |
| sha unchanged | `sha256sum run/pool-admit-bin/rpcw-hip/strata` = 5a699be15a515adc4577589601...; row and note both say 5a699be1 |
| snapshot date unchanged | old note (aa154ab633^ :414) and new note (:418) both "2026-11-21 17:15" |
| budget unchanged | 36864 present in prod-config-ud-iq3xxs-dflash-w4-q4_0-mixed.json |
| no other fact changed | diff of the moved note: only "the table above" -> "the whole 'What is serving' table above", "The row" -> "Its 'Prod config' row", "this row" -> "that row"; no number, path or sha altered |

Marking direction: correct. A reader landing on :412 alone sees "superseded ... see the note below
this table" and is sent to the note; a reader of the whole table gets the same. The previous defect
(the row reading as current prod for an isolated reader) is closed.

## 4 Line-number references - CONFIRMED

| Test | Evidence |
|---|---|
| note identified by heading text | :3672 quotes "NOTE 2026-12-08: the whole 'What is serving' table above is the 2026-11-21 17:15 snapshot" and the table heading |
| old pointer declared PRE-MOVE | :3672 "the earlier CHAMPION.md:413-419 pointer describes the PRE-MOVE layout and no longer addresses the note - this entry supersedes that pointer" |
| 3661/3666 not edited in place | prefix equality of 879498 B between aa154ab633^ and aa154ab633 proves no earlier line changed |
| other stale pointers | only two CHAMPION.md:<n> refs exist in the journal: :3661 "CHAMPION.md:412" (still correct - the row is still at 412 and its factual text is unchanged) and :3666 "CHAMPION.md:413-419" (declared pre-move). No CHAMPION.md:<n> pointer in the operator report. No other now-wrong pointer found |

## 5 Append-only and integrity - CONFIRMED

| Test | Result |
|---|---|
| prefix sha256 | 016da9f60835c2f9558e8953cf1f59f330b8cc3ea62880e2591c9a5f0162ad97, identical to aa154ab633^ and to the new file's first 879498 B (cmp clean) |
| size | 879498 -> 882734 B, 3668 -> 3672 lines (+4, +3236 B); 0 deleted content lines |
| last byte | 0x0a |
| NUL / CR | 0 NUL (`tr -d \0 | cmp` clean), 0 CR |
| header form | new entry "2026-12-08 23:1x - REMEDY RECORD REPAIR ..." matches the dominant date-prefixed entry form (376 date-prefixed lines vs 64 '##' headings) and the two preceding entries (:3658, :3664) |

## 6 Scope - CONFIRMED

`git show --name-only aa154ab633` = CHAMPION.md and
bench/fault-va/out/live-racedraw-20261204/JOURNAL-live-racedraw-20261204.md only. No launcher, no
EXPECTED_ENGINE_SHA256, no run_lent_ab_driver_20261208.sh, no gate, no proof. CHAMPION.md's only
hunk is @@ -409,19 +409,20 @@.

## 7 Residual

| Question | Answer |
|---|---|
| can a reader conclude the launcher gates the engine binary? | The repair adds no such claim. Residual is unchanged: journal:3636 "launcher md5 gate PASS 47fd88c5..." still stands in place and is corrected only later at :3647; the live launcher performs no md5 enforcement (driver :32 / fire :164 pin 2671f06a externally). Pre-existing, not created or worsened here |
| can a reader conclude the supervisor stall is proven cured? | No. :3648 explicitly limits the proof to "the fixed CODE IS LOADED, not that the stall is CURED"; :3670/3671 assert nothing about a cure |
| "PROMOTED 2026-12-09" header | Exists at CHAMPION.md:3 ("PROMOTED 2026-12-09 ~19:37Z"). It is future-dated relative to today 2026-12-08 and internally odd: it was added by 8ecde5d937 dated 2026-12-07 21:34:07 (`git log -L 1,8:CHAMPION.md`). The same 2026-12-09 labelling appears in launcher comments and pin directory names, so the record uses a label date ahead of commit dates. **Pre-existing, not a defect of aa154ab633** (its only CHAMPION hunk is :409-424); the repair inherited the reference |

## Minor notes (non-blocking, record only)

| Item | Note |
|---|---|
| :3670 locator | "The three occurrences (the 22:3x and 23:0x entries and the operator report QUALIFIERS table)" - the two journal occurrences are both inside 23:0x entries (:3662, :3667); the 22:3x entry at :3646 does not contain the sentence. Reader searching :3646 finds nothing. Facts about the launcher unaffected |
| :3671 "roughly 80%" | estimate overstates duplication (md5 cascade and CHAMPION detail are absent from f44ede214f); the same sentence then names the split correctly |

## Verdict

All three rejected defects are repaired, honestly and append-only: the false sentence is refuted
and labelled with the true commit, date, mtime and the precise "behaviour, not file" reading; the
supplement's framing is corrected with the real content of 0191ae56eb stated; the CHAMPION table is
whole, the note is below it, and :412 is marked for an isolated reader. Integrity, scope and the
line-pointer handling verify. Remaining items are one surviving false sentence at journal:3664
(append-only convention applies, rebutted at :3671) and two soft wording estimates - none can lead a
reader to a wrong fact about the launcher, the engine or the round.

REMEDY RECORD REPAIR: APPROVED
