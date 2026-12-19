# HARNESS REVIEW — f281f7ad (anchor-aware class gate + A0)

Read-only static review. No GPU, no :8009, no boots, no edits/commits.
Subject: commit f281f7adcd2ea3088f59c556457252c10d599ea4 (branch
fixer/castagna-p1-p5-20261202), file
bench/fault-va/fire_gpu_stage_profile_window_20261208.sh, md5
097b86ecfebe6a6479cefc60a307599c, 1328 lines. Pre-commit baseline 203b39ed36
(materialized to run/a1-audit-20261208/window-203b39ed36.sh).

## H1..H6 grades

| # | Check | Grade | Basis |
|---|---|---|---|
| H1 | Config env overrides launcher export; boot path goes through server.py | PASS | serve/server.py:4748 env=dict(os.environ); :4762-4763 env[k]=str(v) over it. launcher:150 runs serve/server.py --config. prod config env STRATA_GEN_ANCHOR="1". |
| H2 | Anchor probe + propagation + banked labelling | PASS (2 defects) | proc_environ_value uses tr '\0' '\n' then sed+tail -1 (correct NUL split); call sites pass "$A1_ANCHOR"/"$A0_ANCHOR" explicitly (722/775). D2, D3 below. |
| H3 | sha literals, verdict pairing, 174/212 | PASS (3 defects) | Both literals byte-identical to on-disk records (below). Pairing is anchor->exp->MATCH, so a wrong pairing yields UNEXPECTED. D1, D4, D5 below. |
| H4 | Direct ab9_driver call == compare-driver leg path | PASS | argv is arg-for-arg identical (below); SCCACHE_ROOT only feeds prep/cycle, not leg. --texts-dir is real (ab9_driver.py:343) and lands in <legdir>/texts. |
| H5 | Default path unchanged vs 203b39ed36 | PASS | restore_prod, on_signal, on_exit, boot_window, stop_window, ctest_phase all BYTE-IDENTICAL; remainder block BYTE-IDENTICAL. |
| H6 | Safety invariants | PASS | no pkill/pgrep/kill -9; traps on_exit EXIT + on_signal INT/TERM (exit 130); RESTORED idempotent; md5 gates before any prod touch; stop via on-disk ./stop-prod.sh. |

## H1 — precedence (verified)

- serve/server.py:4748 `env = dict(os.environ)`; :4762-4763
  `for k, v in (cfg.get("env") or {}).items(): env[str(k)] = str(v)`.
- launcher:150 `"$PY" "$WORK/serve/server.py" --engine strata --config "$CONFIG" ...`.
- prod-config-20261208-park-gain-60000-ram-2048-armed.json env.STRATA_GEN_ANCHOR="1".
- Therefore A1 (mode a1, no override) = anchor ON -> 1f2fa267; A0 (mode a0 sets
  config env 0) = anchor OFF -> ad834eb0.
- CORRECTION: the carrier for THIS window is the CONFIG env block, not the
  launcher export. The window boots launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh
  (md5 47fd88c5e854a06e71952d408479c6b1), which does NOT export
  STRATA_GEN_ANCHOR; only its comments (:39, :46) name it. The script's comments
  at :339, :427-431 and :730-737 cite
  launch-prod-anchorfix-k1-...:69-71. The precedence statement is right; the
  carrier attribution is wrong (D3).

## H2 — probe correctness

- proc_environ_value: `tr '\0' '\n' < /proc/$pid/environ | sed -n "s/^$name=//p" | tail -1`.
  Splits on NUL (never tr -d), takes the last occurrence. Correct; the 15:09
  collapse cannot recur. proc_environ_count uses the same split.
- anchor_read: v = value; LEG_ANCHOR=1 iff v=="1" else 0.
- engine_identity calls anchor_read, then asserts VERIFY presence/absence.
- class_gate picks exp from the anchor argument; A1=1, A0=0 come from the
  /proc probe, A1 banked=1 is labelled "recorded, not probed".
- Banked A1 assumption is consistent with the banked evidence: 6 checkpoints and
  1f2fa267 are exactly the anchor-ON behaviour (G1 phase-C).

## H3 — literals (diffed on disk)

| literal | script value | on-disk source | match |
|---|---|---|---|
| AD834E_SHA | ad834eb0..2d42b60db | ws0-baseline-20261205/CHAMP-A-pp80k.json sha256 | identical |
| ANCHOR_SHA | 1f2fa267..9ab1a375aa | a1-clean + a2-profile cmp-champ-p1-pp80k.json | identical |

174 of 212: my phase-C G1 table has all six era legs at seg1 acceptance
174/212 (pristine champ/prev, hunt A/B anchor-off; A1/A2 anchor-on). No
fill-3934 leg contradicts it. BUT the fill-3683 repeat window shows 161 of 243
on the SAME 80066 request, so the figure is fill-epoch dependent, not
anchor-dependent (D1).

## H4 — argv equivalence

Old (speed_compare_20261209.sh:171-190, LEG_MODE=first):
ab9_driver.py --arm cmp-champ --leg p1-pp80k --kind prefill --ctx 442851
--prompt-file $CORPUS --max-tokens 512 --out $BASE/records
--elog $BASE/logs/cmp-champ.engine.log --hlog $BASE/logs/cmp-champ-helper.log
--url http://127.0.0.1:8009/v1/chat/completions --engine-pid $EPID

New (window :537-552, TEXTS_DIR non-empty):
identical, plus --texts-dir "$legdir/texts".

BASE=$SCBASE=$legdir; ARM=champ; PASS=1 -> p1-pp80k; PY same venv in both
(speed_compare:17, window:135). SCCACHE_ROOT is consumed only by prep/cycle/
wipe, never by leg, so its absence changes nothing. ab9_driver.py:383-386 writes
into a.texts_dir directly.

## Defects

| # | sev | where | defect | fix |
|---|---|---|---|---|
| D1 | MEDIUM | class_gate :611-619 | 174/212 is required without requiring the fill epoch. At fill 3683 the same request gives 161/243, so a fill drift prints CLASS-MISS and is misread as box state. | require RES==3934 (or print CLASS-MISS-FILL when RES!=3934) alongside the sha. |
| D2 | MEDIUM | class_gate :585-617 + A0 :766-771 | A0 can print CLASS OK (STRICT, anchor ON) if the config override failed, because exp is chosen from the probed anchor and a failed knob leaves anchor=1 (A0==A1). The KNOB-INCOMPLETE warning is emitted but the gate still returns 0. | in the A0 call, require anchor==0 for CLASS OK; else return 1 with CLASS-MISS-KNOB. |
| D3 | LOW | anchor_read :427-431, banked :730-737 | comments cite launch-prod-anchorfix-k1-...:69-71 as the carrier; this window boots launch-prod-ud-... and the carrier is the config env block. | name the config env + server.py lines; keep the launcher export as the override target. |
| D4 | LOW | anchor_read :439-444 | unreadable/missing environ yields v empty -> LEG_ANCHOR=0 silently; for A1 that becomes a false CLASS-MISS instead of an explicit probe failure. | if [ -z "$v" ]; say ANCHOR-PROBE-FAIL; return 1. |
| D5 | LOW | run_leg :537-552 texts path | direct call does not check that the record landed (the compare path prints it). | add [ -f "$legdir/records/cmp-$ARM-p1-pp80k.json" ] after the call. |
| D6 | INFO | :169-172 | ANCHOR_SHA comment says "prod's launcher exports" it; config env carries it. | wording only. |

## Open items adjudicated

- U3 (MIN_TOKENS under anchor=0): no residue.
  gen_anchor_should_capture (include/strata/program/conv_cache.hpp:154-157)
  returns `knob_on && ...`, so 0 short-circuits before T>=min_tokens.
  gen_anchor_min is parsed unconditionally but is inert; the only side effect is
  the one-time `gen_anchor_gated` lambda, which prints only when the knob is on
  (generate.cpp:23151-23160).
- U5 (residency field): confirmed. Emitter at
  /mnt/srcds/Strata-wt-helper-ipc/src/program/generate.cpp:17449-17454, hid is
  incremented at :17359 when helper_tier_p->holds(l,e); the banked 3934 IS this
  field. Emitted once per boot when STRATA_COLD_FILL>=1; residency_of returns
  "n/a" when absent. Fresh boots are expected to print it (banked logs: one line
  per boot, 9493/3934 or 9744/3683).

## Corrected wording

1. :169-172 ANCHOR_SHA comment -> "The GEN_ANCHOR=1 variant of the same class.
   The prod CONFIG env carries STRATA_GEN_ANCHOR=1 (prod-config-20261208-...),
   overlaid by serve/server.py:4762-4763, so prod's cold completion is this sha."
2. :339 / :427-431 / :730-737 -> "carried by the config env block; the launcher
   export (anchorfix:69-71) is only the value the config overrides."
3. class_gate comment -> add "174 of 212 and the sha are both fill-epoch
   predicates: valid at fill-mib 7500 / 3934; 3683 reports 161 of 243."

## Verdict

APPROVED WITH FIXES for future-fire readiness. D1 and D2 are the gating
items: both can mislabel a result rather than crash, and both are one-line
guards. H1-H6 themselves hold: precedence, probe, literals, comparability,
default-path no-regression and safety are all intact. No fire is proposed; the
freeze stands.

## Recheck — 45a5c8143b (D1-D6 confirmation)

Scope: exactly commit 45a5c8143b8fe524e45176855146882cd0b2e87a (branch
fixer/castagna-p1-p5-20261202), md5 b0459ccd80630e262a903669ccbfba2b, 1384
lines. Read-only; no fire.

| # | Status | One-line evidence |
|---|---|---|
| D1 | **NOT** (partial) | class_gate live path is right (:647 CLASS-MISS-FILL when RES!=3934), but the ANALYZER banked recompute compares `str(A1_RES)=="3934"` while the shell passes `A1_RES=BANKED`; "BANKED" is not in the fallback tuple (:1057), so the banked 15:03 leg (resident 3934) reports class 0. Also residency_of's regex never matches (N2). |
| D2 | **RESOLVED** | A0 call passes `req_anchor=0` (:822); mismatch returns 1 with "A0 GATE FAIL" (:634-635); analyzer prints CARRIER-FAILED and never MATCH (:1182). Fails closed. |
| D3 | **PARTIAL** | Shell comments updated (ANCHOR_SHA :171-174, prep a0 :337-345, anchor_read :432-441, banked :777-783), but the analyzer A1_ANCHOR comment (~:1051-1055) still says "booted by the promoted launcher, which exports STRATA_GEN_ANCHOR=1 (launcher:69-71)". |
| D4 | **NOT** | anchor_read is right (empty -> "" + rc 1 at :446-452; "0" -> LEG_ANCHOR=0), but `anchor=${4:-${LEG_ANCHOR:-1}}` (:599) turns an empty argument into 1, so the `[ -z "$anchor" ]` guard (:627-630) is dead; `engine_identity` still does `anchor_read \|\| true`, so A1 with an unreadable environ can certify CLASS OK. |
| D5 | **RESOLVED** | record-landed check added (:560-570): prints wall/sha or "WARNING leg record MISSING". Warns, does not fail (matches "check"). |
| D6 | **RESOLVED** | ANCHOR_SHA comment now names the config env + server.py:4751 + 4760-4761 (:171-174). |

### D4 expansion proof (run/a1-audit-20261208/test_d4_expansion.sh)

| arg4 | LEG_ANCHOR | anchor | guard |
|---|---|---|---|
| '' | '' | 1 | dead |
| '' | 1 | 1 | dead |
| '0' | '' | 0 | n/a (correct anchor-off) |
| '1' | '' | 1 | n/a |

Legitimate "0" is safe. The failure is that an EMPTY probe also becomes 1, so the
guard cannot fire. Fix: `${4-${LEG_ANCHOR:-1}}` (unset-only default) and/or
`anchor_read || return 1` in engine_identity.

### Citation ruling (my own H1 citation was wrong)

| item | finding |
|---|---|
| launcher actually run | `$WORK/serve/server.py`, `WORK=run/port0218-server` (launcher :21, :150); the path resolves to itself, not a symlink. |
| live copy | run/port0218-server/serve/server.py: `env = dict(os.environ)` at **4751**, `for k, v in (cfg.get("env") or {}).items():` at **4760**, `env[str(k)] = str(v)` at **4761**. |
| v0215 copy | /mnt/srcds/Strata/v0215/serve/server.py has the same code at 4518/4527 — a different file, not what the launcher runs. |
| ruling | The fixer's 4751 + 4760-4761 is CORRECT. My earlier 4748/4762-4763 was wrong (counted from a sed window). The script should keep the live-copy citation. |

### New defects

| # | sev | where | defect | fix |
|---|---|---|---|---|
| N1 | **MEDIUM** | interpreter :1057-1067 | banked A1 passes `"BANKED"`, which is not in `("", "SKIPPED")`, so `str(A1_RES)=="3934"` is false and the banked 3934 leg is classed 0. | add "BANKED" to the fallback tuple (then residency_of reads the log). |
| N2 | **MEDIUM** | :998-1004 | `re.findall(r"\((\\d+) helper-resident", text)` never matches "streamed set 9493 pairs (11149 VRAM-, 3934 helper-resident excluded)"; it returns []. | drop the leading `\(`: `(\\d+) helper-resident`. |
| N3 | LOW | :1182 | an A0 probe FAILURE (A0_ANCHOR="") prints CARRIER-FAILED, not ANCHOR-PROBE-FAIL. | branch on empty first. |
| N4 | LOW | ~:1051-1055 | analyzer comment keeps the launcher-export attribution (D3 remainder). | align with the shell wording. |

### No regression vs H1-H6

| check | result |
|---|---|
| traps / pkill / pgrep / stop-prod / restore_prod | untouched by the diff (grep: NONE) |
| ab9_driver argv | unchanged (only the post-call record check was added) |
| remainder block | BYTE-IDENTICAL to 203b39ed36 |
| restore_prod / on_signal / on_exit / boot_window / stop_window / ctest_phase | all IDENTICAL to 203b39ed36 |

HARNESS: REJECTED — D1 banked recompute and D4 empty-probe guard are not resolved
(both fail open/mislabel); fix N1 and use `${4-...}` (or `anchor_read || return 1`),
then re-confirm. No fire is scheduled.

## Recheck 2 — 29b05f3331 (N1-N4 + D4 close-out)

Scope: exactly 29b05f33311d90258c52dd5ed6162a9042d93002, md5
3dd4bc0fde60a88b041fc8f09b67d2b2, 1421 lines. Read-only; no fire.

| # | Status | Evidence |
|---|---|---|
| N2 | **RESOLVED** | `re.findall(r"(\\d+) helper-resident", text)` returns `3934` on BOTH banked logs (a1-clean, a2-profile). Each log: boots=1, helper-resident-lines=1, pattern hits=['3934']. No unintended number matched. |
| N1 | **RESOLVED** | Fallback tuple is now `("", "SKIPPED", "BANKED")` (:1079-1082), so the banked leg reaches residency_of_file and gets 3934 -> `str(A1_RES)=="3934"` passes. |
| N1 deviation (residency_of_file) | **BLESSED** | Justified: cold-fill at byte 11725, record elog_start 12292 -> the line PRECEDES the slice and `bytes(a,a+400k)` does not contain it. Whole-log read is sound here: each banked log has exactly 1 boot and 1 occurrence, and prep_config renames an existing elog to `.prev-<ts>` so leg dirs are single-boot by construction. Condition: a log that ever accumulates >1 boot would let `ms[-1]` take the last boot's line; that path is only used when `a1_res` is ""/SKIPPED/BANKED. |
| D4 | **RESOLVED** | Shipped `anchor=${4-${LEG_ANCHOR-}}` (:602): unset arg + unset LEG_ANCHOR -> `""` -> guard FIRES; empty arg -> `""` -> FIRES; `"0"` -> 0 certifies (valid anchor-off); `"1"` -> 1 certifies; LEG_ANCHOR=1 + empty arg -> `""` (does NOT inherit 1). `engine_identity` is fail-closed: `anchor_read || { say "..."; return 1; }` (:469); no `|| true` remains on the anchor path. Banked mode never probes and still certifies via A1_ANCHOR=1. |
| N3 | **RESOLVED** | Analyzer order: `A0_ANCHOR==""` -> ANCHOR-PROBE-FAIL (:1208-1212); `elif != "0"` -> CARRIER-FAILED; else normal. Knob line prints `UNKNOWN` for empty (:1407-1409). A0_ANCHOR keeps `""` (:1181-1183). |
| N4 | **RESOLVED** | Analyzer comment now cites the prod CONFIG env + `serve/server.py:4751 + 4760-4761` (live `run/port0218-server` copy) and demotes the launcher export to the overridden value (:1069-1075). |

### Regression scan (29b05f3331 vs 45a5c8143b)

| check | result |
|---|---|
| diff hunks | only engine_identity (:466), class_gate (:602), residency_of (:1009), residency_of_file (new :1016), A1 comment/res (:1072, :1079), A0_ANCHOR/RES/print (:1181, :1194, :1208), A2_RES (:1321), knob line (:1404-1409) |
| traps / pkill / pgrep / stop-prod / restore_prod / ab9_driver argv | **NONE** touched |
| remainder block | **IDENTICAL** |
| restore_prod / on_signal / on_exit / boot_window / stop_window / ctest_phase | all **IDENTICAL** |

### Residual notes (non-blocking)

| # | sev | note |
|---|---|---|
| R1 | INFO | observer mode (A2) never reaches the strict empty-anchor guard; an empty anchor there would print "ON". A2 records only and is never a verdict input, so this cannot certify anything. |
| R2 | INFO | residency_of_file multi-boot condition above; enforced by prep_config's per-leg elog rename. |

HARNESS: APPROVED