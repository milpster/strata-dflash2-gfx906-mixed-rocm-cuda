# AUDIT - wording survivor closure 3506af7f80 (one-item confirmation)

Scope: judge ONLY whether the flagged survivor (journal:3664 verbatim "carried only the run start
times", :3671's "roughly 80%") is now closed, and whether closing it added anything new. Read-only,
CPU only: no GPU, no boot, no :8009 access, no prod write, no signal, no commit. Read 2026-12-08
23:27-23:35. Commit 3506af7f80, parent aa154ab633's successor, one file, +3/-0.

## Verdicts

| # | Check | Verdict |
|---|---|---|
| 1 | Supersession unambiguous | CONFIRMED |
| 2 | Percentage corrected, not restated | CONFIRMED |
| 3 | Append-only and integrity | CONFIRMED |
| 4 | No new defect in the new entry | CONFIRMED |
| 5 | Scope exactly one file | CONFIRMED |
| 6 | Cumulative: no surviving "nearly empty" / "gate" / "cured" claim in the remedy entries | CONFIRMED |

## 1 Supersession

| Reader position | Text |
|---|---|
| :3664 | "CONSOLIDATED REMEDY RECORD ... (supplements the 23:0x entry above; that entry exists - commit 0191ae56eb, journal line 3658 - but carried only the run start times, so this one carries the run-level evidence an audit reader needs)." |
| :3674 | "the opening line ... (journal :3664 - "supplements ... but carried only the run start times") is SUPERSEDED. The accurate statement is ... (journal :3671 ...). A reader who meets :3664 first should take :3671 as the correct account." |

:3674 names the line, quotes it, labels it SUPERSEDED and names :3671 as the correct account in the
plainest available form. Distance: :3664 -> :3674 is 10 lines, and :3664 sits inside an entry whose
own content runs to :3668; a sequential reader reaches :3669 (REMEDY RECORD REPAIR) and :3673 within
that span. Append-only forbids editing :3664, so this is the strongest closure the record's own
convention allows. Not fully self-correcting for a reader who stops exactly at :3664, which no
append-only record can be.

Note (minor, non-blocking): the :3664 quote stops at "run start times" without an ellipsis; the
omitted tail ("so this one carries the run-level evidence...") is true and not misleading.

## 2 Duplication figure

| New claim (:3675) | Verified against |
|---|---|
| "roughly 80%" OVERSTATES; overlap "large but below 80%" | f44ede214f added lines: header, verdict, remedy, qualifiers, run evidence - no md5 values and no CHAMPION detail (the only md5/CHAMPION strings in its diff are unchanged context lines) |
| 0191ae56eb holds the md5 cascade and the CHAMPION finding | git show 0191ae56eb added lines: MD5 CASCADE with f337591f/07f60466 -> a31fcb2f/cd95874d; CHAMPION.md:412 finding |
| f44ede214f holds the run-level evidence | events :1033-1036, per-run log lines, clean stops, 1669-token/388 s generation, 173,368-token mid-read |

No new overstatement: "large but below 80%" is a downward correction supported by two named absent
blocks; the entry does not put a number on the overlap.

## 3 Integrity

| Test | Result |
|---|---|
| pre-append sha256 | b8b75ad52fbe1e9a26232a68dd1a06bd33b653e6a5c7f9145dfc03da0c0883bc (matches the audited aa154ab633 output) |
| prefix | new file's first 882734 B byte-identical (cmp), same sha256 |
| size | 3672 -> 3675 lines, 882734 -> 883943 B (+3, +1209 B) |
| deletions | 0 (git --stat 3 insertions, 0 deletions) |
| last byte | 0x0a |
| NUL / CR | 0 NUL, 0 CR |
| :3664 and :3671 | inside the unchanged prefix, therefore byte-identical to 3506af7f80^ |

## 4 No new defect

| Citation | Current file |
|---|---|
| :3664 content quoted | line 3664 is the consolidated entry header; quote accurate to the truncation noted |
| "journal line 3658" | 3658 is the 0191ae56eb entry header - correct |
| :3671 "DEFECT 2 - FALSE FRAMING" | 3671 is that line - correct |
| entry heading "REMEDY RECORD REPAIR" | heading is :3669; :3671 is its DEFECT 2 line. The parenthetical points at the content line, which is what a reader needs. Not a wrong pointer |
| consistency with aa154ab633/:3671 | refines :3671's estimate and says "everything else in the entries above stands"; no fact contradicted |

## 6 Cumulative

| Reading | Survivor | Status |
|---|---|---|
| "entry 1 was nearly empty" | :3664 "carried only the run start times" | survives verbatim, superseded by :3674 (later entry) |
| "launcher gates the engine binary" | none in the remedy entries - :3662 and :3667 state the launcher performs NO checksum check | only pre-existing :3636 ("launcher md5 gate PASS 47fd88c5"), corrected later at :3647; outside these entries, unchanged by this lane |
| "supervisor stall proven cured" | none - :3667 "proves NOTHING about the cure"; :3648 limits the proof to code loaded | no claim |

WORDING SURVIVOR: CLOSED
REMEDY RECORD LANE: DONE
