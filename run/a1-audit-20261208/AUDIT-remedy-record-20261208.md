# AUDIT - remedy record for RECORD CORRECTIONS: REJECTED (3e4d511532, 0191ae56eb, f44ede214f)

Scope: verify the three commits claim true, preserve the other lane's uncommitted work, close the
md5 cascade, and do not weaken or duplicate the record. Read-only, CPU only. No GPU work, no boot,
no :8009 access, no signal, no prod state write. Evidence read 2026-12-08 22:58-23:10.
Paths relative to /mnt/srcds/Strata. Branch fixer/castagna-p1-p5-20261202; HEAD moved to
be686b7c01 (another lane, 23:04:27) after the three commits; all three remain ancestors.

## Verdicts

| # | Check | Verdict |
|---|---|---|
| 1 | Comment-only, true, sha from PIN files | CONFIRMED |
| 2 | Uncommitted EXPECTED_ENGINE_SHA256 preserved | CONFIRMED |
| 3 | md5 cascade complete | CONFIRMED (no pin of either armed launcher exists) |
| 4 | CHAMPION.md:412 snapshot claim | CONFIRMED accuracy; **REFUTED placement** (note splits the table; :412 still unmarked) |
| 5 | Journal/report append-only; duplication | CONFIRMED integrity; supplement **flagged** (false framing + heavy duplication) |
| 6 | Every number sourced | CONFIRMED except one **REFUTED** sentence ("unchanged since 2026-12-07 21:34") |
| 7 | No actor invented | CONFIRMED |
| 8 | Scope exactly the three commits' files | CONFIRMED |
| 9 | Unmarked risk | (a) partly survives; (b) no claim survives |

## 1. Comment-only and true - CONFIRMED

| Test | Result |
|---|---|
| `git show 3e4d511532` on both launchers | 6 changed lines per file (3 removed, 3 added), **0 non-comment**; 191->191 and 165->165 lines |
| bash -n on the committed blobs (extracted to probes-remedy/A.committed.sh, B.committed.sh) | rc=0 both; worktree copies also rc=0 |
| Provenance text | A :56-58 names `run/candidate-pin-20261209-anchorfix-k1`, engine `76fdc2f4...46ba`, helper `9d16742d...57b2`; B :40-42 names `run/candidate-pin-20261201-upstream-ports`, engine `6e2b48f4...a70c`, helper `9d16742d...57b2` |
| sha source (not prose) | `run/candidate-pin-20261209-anchorfix-k1/PIN-SHAS.txt` and `run/candidate-pin-20261201-upstream-ports/SHA256SUMS`; `sha256sum` of both live binaries matches both files exactly |
| "binary it actually boots" | A: BIN and CONFIG default both resolve to the k1 pin; config `exe` = k1 pin engine. B: BIN and CONFIG default both resolve to upstream-ports. Live cross-check: `/proc/3091676/exe` = `run/candidate-pin-20261209-anchorfix-k1/rpcw-hip/strata` (engine still alive, started 22:53:22) |
| Launcher-self-md5 implication | none: `grep -i 'md5|checksum'` is empty in both committed launchers and in the live launcher. A **does** enforce the engine sha at :118-124 (a different, real gate). The earlier false "launcher checksum gate" sentences still survive only as history (journal :3636, :3645; report :813) with corrections attached at :3647 and report :832-838 - the accepted append-only convention, not reintroduced by this remedy |

Residual wording (non-blocking): A's header :4 says "ALL gates:" but only the engine sha is
machine-enforced; the oracle-approval / no-subagent / operator-go items are process gates. Soft
imprecision, not a checksum claim.

## 2. Uncommitted hunk preserved - CONFIRMED

`EXPECTED_ENGINE_SHA256` in `launch-prod-anchorfix-k1-parkgain60k-ram2048-armed-20261209.sh`:

| Blob | Value |
|---|---|
| 3e4d511532^ :118 | `FILL_AT_PARENT_VERIFICATION` |
| 3e4d511532 :118 | `FILL_AT_PARENT_VERIFICATION` |
| HEAD :118 | `FILL_AT_PARENT_VERIFICATION` |
| worktree :118 | `76fdc2f4...46ba` (the other lane's fill) |

`git diff` for the file is exactly that one line; `git status` still shows it modified. Not
staged, not committed, not reverted. The launcher's B hunk never existed.

## 3. md5 cascade - CONFIRMED (nothing to repoint)

| Launcher | Pre-edit md5 | Post-edit committed md5 | Worktree md5 |
|---|---|---|---|
| A (anchorfix-k1 armed) | `f337591fc7fef8798cfbc2783a400a99` (verified from 3e4d511532^ blob) | `a31fcb2f4b6a993801361439f237cdc6` (verified) | `d030f028...` (differs by the fill) |
| B (anchor armed) | `07f60466a00e7aa57cd3980e6142f42f` (verified) | `cd95874d81fc5922f9d7e6552c08a3b6` (verified) | same |

Tree-wide search by hash and by filename: neither old md5 appears in any live pin or frozen
baseline; the only occurrence is the new journal line that records them. The only launcher-md5 pins
in the tree target the **live** launcher, not these two: `run_lent_ab_driver_20261208.sh:16` =
`2671f06a` (matches `md5sum launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh`), `fire_gpu_stage_profile_window_20261208.sh:164`
= `2671f06a` (matches), frozen `run/a1-audit-20261208/window-203b39ed36.sh:146` = `47fd88c5`
(intentionally frozen; fails closed with GATE-MISS). A stale pin of either armed launcher cannot
false-abort or false-pass the queued round because no gate references them; the driver's gate is
on the live launcher and currently matches.

## 4. CHAMPION.md:412 - accuracy CONFIRMED, placement REFUTED

- `prod-config-ud-iq3xxs-dflash-w4-q4_0-mixed.json` `exe` = `run/pool-admit-bin/rpcw-hip/strata`,
  sha256 `5a699be15a515adc...` - verified on disk. So "tuple B (engine 5a699be1)" is true for the
  file it names; the snapshot claim holds.
- The NOTE (3e4d511532) at :414-419 was inserted **inside** the "What is serving" part table:
  header :409-410, rows :411-412, blank :413, note :414-419, then rows :420-422. In GitHub markdown
  the table ends at the blank line, so the last three rows (240k test config, Bisect point, Pack)
  lose their header and render outside the table. The commit message and journal entry 2 say the
  note is "under that table" / "under the CHAMPION.md 'What is serving' table" - it is not.
- Ambiguity: :412 itself is unchanged and unmarked. A linear reader meets the note two lines later;
  a reader who greps or sees only the rendered row still reads "Prod config ... tuple B" as current.
  The audit's finding is mitigated, not eliminated.
- Pre-existing, outside these commits: the note points at the "PROMOTED 2026-12-09" header (:3),
  which is dated in the future relative to this read (2026-12-08). Not introduced here; noted with
  uncertainty about the record's date convention.

## 5. Journal integrity and duplication

| Test | 63d6d6db6c -> 0191ae56eb | 0191ae56eb -> f44ede214f |
|---|---|---|
| bytes | 871748 -> 875636 | 875636 -> 879498 |
| prefix byte-identical | TRUE (cmp clean) | TRUE (cmp clean) |
| sha256 | db746e33dc32... at 0191 (as claimed) | prefix sha unchanged |
| addition | +6 lines, 3888 B, 0 NUL, 0 CR | +5 lines, 3862 B, 0 NUL, 0 CR |
| ends 0x0a | TRUE | TRUE |

Operator report (0191ae56eb): 98254 -> 99648 B (+1394 B), prefix byte-identical, 0 NUL/CR, ends
0x0a. No earlier entry edited or reflowed (prefix equality makes it impossible).

Duplication verdict: **legitimate supplement, harmful framing.** Entry 2 (:3664-3668) repeats
entry 1's (a) verdict, (b) remedy with the same three shas and line refs, (c) all three qualifiers
in near-identical words, and (d) the four run times. It omits entry 1's md5 cascade, CHAMPION
detail and orphaned-commit mechanic; it adds the run-level evidence (log line citations, clean-stop
lines, the 1669-token done line, state epochs, no events after :1036). Its opening claim that the
earlier entry "carried only the run start times" is false - entry 1 carried the verdict, the
remedy, the md5 cascade, the CHAMPION finding and all three qualifiers. Example overlap:
entry 1 "the first boots run/candidate-pin-20261209-anchorfix-k1, engine
76fdc2f4f5bac498f70569183e27189fc788033dc8fa0d07e4fdd3d67f8346ba, helper 9d16742d..." vs entry 2
"(b) ... the first: run/candidate-pin-20261209-anchorfix-k1, engine sha256 76fdc2f4f5bac498...
helper 9d16742d...". The two entries agree, so no reader is sent in two directions, but a reader
trusting the framing will skip entry 1 and miss its md5/CHAMPION content.

## 6. Claim sourcing - CONFIRMED except one sentence

| Claim | Source | Result |
|---|---|---|
| starts 22:38:17 / 22:39:59 / 22:43:27 / 22:53:20 | log names `...-20261208-223817-2391296`, `-223959-2468302`, `-224327-2631545`, `-225320-3089409` (all four files exist) | yes |
| events :1033-1036, "gen 1 stopping: launcher exited" | `run/prod-swift15-f16kv-mixed-supervisor-events.log`: 1036 lines; :1033 22:38:15, :1034 22:39:57, :1035 22:43:24, :1036 22:53:04; nothing after :1036 | yes |
| 223817 log:17 ready, :20 stopping, :21 stopped | exact lines | yes |
| 223959 log:15 ready, :18 stopping, :19 stopped | exact lines | yes |
| 224327 :114 done 1669 tokens / 388 s / 29.1 tok/s / 97.9% / +12.4% | exact line | yes |
| 173,368-token mid-read, log:115-119, 10-44 s | exact lines | yes |
| state 1796766800 = 22:53:20, attached 1796766873 = 22:54:33; generation 1, supervisor 3089408, engine 3091676, server 3090165, helper 3089415 | state file and `ps` | yes |
| engine /proc/3091676/exe = k1 pin | readlink | yes |
| old pids 9240/9271/10223/11750/9334 gone | /proc | yes |
| orphaned commit: 791b6e30ef 22:59:19, reset to 3602732612 22:59:21, 63d6d6db6c 22:59:21, recommit 3e4d511532 22:59:47; content identical | reflog; `git diff 791b6e30ef 3e4d511532` empty | yes |
| exits :72, :81, :84-86, :88, :136, :142; `--stall-timeout 600` :79 | exact lines on the live launcher | yes |
| **"the launcher is unchanged since 2026-12-07 21:34"** | **false as written**: the live launcher was last changed 2026-12-08 22:38:32 by f240f40250 (mtime 22:35:12), the same commit the journal earlier documents; only its *behaviour* is unchanged | **REFUTED** |
| "session store cannot be read past its last checkpoint (a reported constraint, not re-verified here)" | self-declared unverified | honest hedge |

The flagged sentence appears three times: journal entry 1, journal entry 2 (c)(3), and the operator
report QUALIFIERS table. The conclusion it supports (600 s predates the fix and proves nothing about
the cure) is independently true; the supporting sentence is not.

## 7. No actor invented - CONFIRMED

Entry 1: "unattributed, not my lane and not established as anyone's"; "This lane did no boot, no
stop, no signal, no :8009 request". Entry 2: "THE ACTOR IS NOT IDENTIFIED ... NO lane of this
session was authorized to boot anything"; "no boot, no stop, no signal and no :8009 request". No
wording attributes the four runs to the operator or any named party; the only "another lane"
statement is about the commit reset (proven by reflog), not the boots.

## 8. Scope - CONFIRMED

| Commit | Files |
|---|---|
| 3e4d511532 | CHAMPION.md, launch-prod-anchorfix-k1-...-armed-20261209.sh, launch-prod-ud-...-anchor-armed.sh |
| 0191ae56eb | JOURNAL-live-racedraw-20261204.md, operator-report-20261207-autonomous-window.md |
| f44ede214f | JOURNAL-live-racedraw-20261204.md |

No other file, no evidence rewrite (both append-only prefixes prove it), no measurement parameter
touched (launcher diff is comments only; the fill is not in any blob; the gate/driver/proof working
copies are untouched by all three commits).

## 9. Unmarked risk

- (a) "the launcher gates the engine binary": the armed launcher A does gate the engine sha
  (:118-124). The **live** launcher gates nothing; the historical sentences asserting a launcher
  md5 gate still stand at journal :3636/:3645 and report :813, corrected only later. A reader who
  stops at those lines can still believe a launcher checksum gate exists. This is unchanged from
  the previous audit; the remedy did not add a new instance. The unmarked CHAMPION :412 row adds an
  adjacent risk: the table row still reads as current prod.
- (b) "the supervisor stall is proven cured": no entry claims it; both entries state 600 predates
  the fix and proves nothing. No unmarked cure claim.

## Findings (record, not mechanics)

1. **False sentence** (3 occurrences): "the launcher is unchanged since 2026-12-07 21:34" - the
   live launcher was changed 2026-12-08 22:38:32 (f240f40250). Say "behaviour unchanged" or
   "the 600 s setting predates the fix".
2. **False framing** in entry 2: the earlier entry "carried only the run start times" - it carried
   the verdict, remedy, md5 cascade, CHAMPION finding and all three qualifiers.
3. **CHAMPION.md note placement**: inserted inside the table (:414-419), orphaning :420-422;
   commit message and entry 2 call it "under that table". Move it below :422 or make it a row.
   :412 remains unmarked for an isolated reader.

The mechanical remedy (3e4d511532), the fill preservation, the md5 analysis and the append-only
integrity are all correct and need no redo.

REMEDY RECORD: REJECTED - the launchers, fill, md5 cascade and append-only evidence all verify, but
the new record asserts a false, self-contradictory sentence (the live launcher was changed today by
f240f40250, not unchanged since 2026-12-07), misdescribes the entry it supplements ("carried only
the run start times"), and places the CHAMPION note inside the table rather than under it, leaving
:412 unmarked. One appended corrective entry plus moving the note (or making it a table row) fixes
it; no launcher or fill change is needed.
