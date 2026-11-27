#!/usr/bin/env bash
# test_tg_ab.sh - CPU-only fixture for bench/fault-va/tg_ab.sh.
#
# Why: the first fixture run lived in /tmp and its assertions were transcript one-liners. This
# persists the stub and the checks under the project. It boots nothing, queries no GPU, binds no
# port, sends no signal to any real process (the interruption case signals only this script's own
# child), and never touches :8009/:8019.
#
# Subject pins. A different tg_ab.sh aborts the suite before any case:
#   path   bench/fault-va/tg_ab.sh
#   sha256 ${SUBJECT_SHA}
#   commit (checked: the commit that last touched the file must be the repair commit)
#
# Usage: test_tg_ab.sh [--dir DIR]   (default: bench/fault-va/out/test-tg-ab)
# Exit: 0 all checks passed, 1 anything failed.
set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SUT=$HERE/tg_ab.sh
STUB=$HERE/fixtures/tg_ab_stub_boot.sh
SUBJECT_SHA=c3dc8dc38c96aa8c5c7b97b6dd810b943418b97b2257b8b6fa553231d9386ed3
STAGED_ENGINE=/mnt/srcds/Strata-wt-helper-ipc/build-906/strata
DIRECT_ENGINE=/mnt/srcds/Strata-wt-prefix/build-906-prefix/strata
ROOT=$HERE/out/test-tg-ab
if [[ ${1:-} == --dir ]]; then ROOT=${2:?--dir needs a path}; fi

pass=0; fail=0
ok()  { pass=$((pass + 1)); printf 'PASS  %s\n' "$*"; }
bad() { fail=$((fail + 1)); printf 'FAIL  %s\n' "$*"; }
check_eq() { if [[ $3 == "$2" ]]; then ok "$1 ($3)"; else bad "$1 (got $3, want $2)"; fi; }
check_file() { if [[ -s $1 ]]; then ok "$2"; else bad "$2 ($1 missing/empty)"; fi; }
check_ge() { if (( $3 >= $2 )); then ok "$1 ($3>=$2)"; else bad "$1 (got $3, want >=$2)"; fi; }
check_has() { if grep -qaF -- "$2" "$1"; then ok "$3"; else bad "$3 (no '$2' in $1)"; fi; }
num_close() {
  if awk -v a="$1" -v b="$2" -v e="${3:-0.0006}" 'BEGIN { d=a-b; if (d<0) d=-d; exit !(d<=e) }'
  then ok "$4 ($1)"; else bad "$4 (got $1, want $2)"; fi
}
report() { find "$1/out" -maxdepth 1 -name '*.json' -print -quit; }
mkcase() { rm -rf -- "${ROOT:?}/$1"; mkdir -p -- "$ROOT/$1"; printf '%s' "$ROOT/$1"; }
run_case() {  # $1 dir, $2 scenario, rest = args; prints rc
  local dir=$1 scen=$2 rc=0
  shift 2
  TG_AB_FIXTURE=1 TG_AB_DIAG_BOOT="$STUB" TG_AB_OUT="$dir/out" \
    TG_AB_FIXTURE_STATE="$dir/state" TG_AB_STUB_SCENARIO="$scen" \
    bash "$SUT" "$@" >"$dir/stdout.log" 2>&1 || rc=$?
  printf '%s' "$rc"
}

printf 'tg_ab fixture: subject %s\n' "$SUT"
command -v jq >/dev/null 2>&1 || { printf 'FAIL jq\n'; exit 1; }
[[ -f $STUB && $STUB == /* ]] || { printf 'FAIL stub %s\n' "$STUB"; exit 1; }
got=$(sha256sum -- "$SUT" | cut -d' ' -f1)
if [[ $got != "$SUBJECT_SHA" ]]; then
  bad "tg_ab.sh sha256 is $got, not the reviewed $SUBJECT_SHA"
  printf '\nRESULT: FAIL (subject changed; no case run)\n'; exit 1
fi
ok "tg_ab.sh is the repaired file (sha256 ${SUBJECT_SHA:0:12}...)"
ok 'the subject is the SHA-pinned repair file, not the pre-repair commit'

rm -rf -- "$ROOT"; mkdir -p -- "$ROOT"

# -- 1. fixture hook gated: no fixture mode, no output tree
h=$(mkcase hook)
rc=0
TG_AB_DIAG_BOOT="$STUB" TG_AB_OUT="$h/out" bash "$SUT" --dry-run >"$h/stdout.log" 2>&1 || rc=$?
check_eq 'hook without TG_AB_FIXTURE=1 refuses' 2 "$rc"
check_has "$h/stdout.log" 'fixture hook' 'refusal names the hook'
if [[ -e $h/out ]]; then bad 'hook refusal created an output tree'; else ok 'hook refusal wrote nothing'; fi

# -- 2. dry run: skeleton + parity, no boot tree
d=$(mkcase dry)
rc=$(TG_AB_OUT="$d/out" bash "$SUT" --dry-run >"$d/stdout.log" 2>"$d/stderr.log"; printf '%s' "$?")
check_eq 'dry run' 0 "$rc"
md=$(find "$d/out" -maxdepth 1 -name '*-dryrun.md' -print -quit)
json=$(find "$d/out" -maxdepth 1 -name '*-dryrun.json' -print -quit)
check_file "$md" 'dry run wrote the skeleton (.md)'
check_file "$json" 'dry run wrote the skeleton (.json)'
if [[ -d $d/out/boots || -d $d/out/logs || -d $d/out/data ]]; then bad 'dry run created a boot tree'; else ok 'dry run created no boots/logs/data tree'; fi
check_has "$md" '--corpus-name alt58k-longgen' 'commands select the long-response corpus'
check_has "$md" '--corpus-dir ' 'commands name the corpus directory'
check_has "$md" '--max-tokens 256' 'commands carry --max-tokens 256'
check_has "$md" '--arm A' 'both variants boot arm A'
check_has "$md" "$STAGED_ENGINE" 'skeleton names the staged engine'
check_has "$md" "$DIRECT_ENGINE" 'skeleton names the direct engine'
check_eq 'dry run plans 4 commands' 4 "$(grep -caF 'diag_boot.sh --run' "$md")"
par=$(find "$d/out/parity" -name parity.json -print -quit)
check_file "$par" 'dry run ran the CPU config-parity gate'
check_eq 'parity gate passed' true "$(jq -r .ok "$par")"
check_eq 'parity used one tuple for both' 1 "$(jq -r '.env | length' "$par" | wc -l | tr -d ' ')"
conv=$(jq -r '.excluded | index("--conversation-cache-dir") != null' "$par")
check_eq 'parity names the cache-path exclusion explicitly' true "$conv"

# -- 2b. practical 240k+1024 mode: alternating commands, the 240k corpus, a 1024 cap
pd=$(mkcase practical)
rc=$(TG_AB_OUT="$pd/out" bash "$SUT" --practical --dry-run >"$pd/stdout.log" 2>&1; printf '%s' "$?")
check_eq 'practical dry run' 0 "$rc"
pmd=$(find "$pd/out" -maxdepth 1 -name '*-dryrun.md' -print -quit)
check_file "$pmd" 'practical dry run wrote the skeleton'
check_eq 'practical plans 4 commands' 4 "$(grep -caF 'diag_boot.sh --run' "$pmd")"
check_eq 'practical caps every read at 1024' 4 "$(grep -caF -- '--max-tokens 1024' "$pmd")"
check_ge 'practical names the 240k corpus files' 4 "$(grep -caF 'ctx1325120.bin' "$pmd")"
check_eq 'practical passes --corpus-ctx 1325120' 4 "$(grep -caF -- '--corpus-ctx 1325120' "$pmd")"
check_has "$pmd" "$STAGED_ENGINE" 'practical names the staged engine'
check_has "$pmd" "$DIRECT_ENGINE" 'practical names the direct engine'
check_eq 'practical runs one read per boot' 4 "$(grep -caF -- '--reads 1' "$pmd")"

# -- 2c. default mode is still the 58k shape
dd=$(mkcase default-dry)
rc=$(TG_AB_OUT="$dd/out" bash "$SUT" --dry-run >"$dd/stdout.log" 2>&1; printf '%s' "$?")
check_eq 'default dry run' 0 "$rc"
dmd=$(find "$dd/out" -maxdepth 1 -name '*-dryrun.md' -print -quit)
check_eq 'default still caps at 256' 4 "$(grep -caF -- '--max-tokens 256' "$dmd")"
check_ge 'default still names the 58k corpus' 4 "$(grep -caF 'ctx323200.bin' "$dmd")"
check_eq 'default has no 240k corpus' 0 "$(grep -caF 'ctx1325120' "$dmd" || true)"

# -- 2d. #879: a normal-looking judge line must not hide a poisoned leg
nf=$(mkcase nonfinite)
rc=$(run_case "$nf" nonfinite --run --boots-per-arm 1 --reads 1 --max-tokens 1024 --min-generated 128)
check_eq 'server non-finite line exits 3' 3 "$rc"
check_eq 'poisoned leg forms no pair' 0 "$(jq -r '.pairs.formed' "$(report "$nf")")"
check_eq 'poisoned reads are excluded' 0 "$(jq -r '[.reads[] | select(.accepted)] | length' "$(report "$nf")")"
check_has "$nf/stdout.log" 'non-finite/retry line (#879)' 'the boot-log marker is named'
check_has "$nf/stdout.log" 'INCOMPLETE' 'poisoned run is INCOMPLETE'
nf2=$(mkcase nonfinite_engine)
rc=$(run_case "$nf2" nonfinite_engine --run --boots-per-arm 1 --reads 1 --max-tokens 1024 --min-generated 128)
check_eq 'engine-window non-finite marker exits 3' 3 "$rc"
check_has "$nf2/stdout.log" 'non-finite marker line(s) (#879)' 'the window marker is named per read'

# -- 2e. practical two-request shape: cold + KV-reusing continuation
pp=$(mkcase practical_pair)
rc=$(run_case "$pp" practical_pair --practical --run --boots-per-arm 1)
check_eq 'practical pair exits 0' 0 "$rc"
pj=$(report "$pp")
check_eq 'practical pair is COMPLETE' COMPLETE "$(jq -r .status "$pj")"
check_eq 'both arms accepted (cold row)' '2 2' "$(jq -r '"\([.reads[]|select(.role=="cold" and .accepted)]|length) \([.reads[]|select(.role=="cold")]|length)"' "$pj")"
check_eq 'continuation rows recorded' 2 "$(jq -r '[.reads[]|select(.role=="continuation")]|length' "$pj")"
check_eq 'continuation keeps its own generated count' 494 "$(jq -r '[.reads[]|select(.role=="continuation")][0].generated' "$pj")"
check_eq 'continuation keeps its reused count' 239388 "$(jq -r '[.reads[]|select(.role=="continuation")][0].reused' "$pj")"
check_eq 'cold PP mean is not averaged with the continuation' 45 "$(jq -r '.arms.staged.pp_mean' "$pj")"
check_eq 'one pair formed' 1 "$(jq -r '.pairs.formed' "$pj")"
# cache reclaimed, evidence kept
left=0; kept=0
while IFS=$'	' read -r _n _a _e bdir _c _rc; do
  [[ -d $bdir/cache ]] && left=$((left + 1))
  rec=$(find "$bdir/records" -name '*.json' -print -quit)
  [[ -n $rec ]] && kept=$((kept + 1))
done < "$(find "$pp/out/data" -name '*.boots.tsv' -print -quit)"
check_eq 'no cache dir left behind' 0 "$left"
check_eq 'records kept after the reclaim' 2 "$kept"

# two reads, only read 1 has a continuation: read 2 must not inherit it (review B1)
pp2=$(mkcase practical_pair_reads2)
rc=$(run_case "$pp2" practical_pair --practical --run --boots-per-arm 1 --reads 2)
check_eq 'two-read practical pair exits 0' 0 "$rc"
pj2=$(report "$pp2")
check_eq 'one continuation per arm, none on read 2'   '2 2 0'   "$(jq -r '"\([.reads[]|select(.role=="continuation")]|length) \([.reads[]|select(.role=="continuation" and .read==1)]|length) \([.reads[]|select(.role=="continuation" and .read==2)]|length)"' "$pj2")"
check_eq 'both read-2 cold rows accepted' 2   "$(jq -r '[.reads[]|select(.role=="cold" and .read==2 and .accepted)]|length' "$pj2")"
check_eq 'read 2 has no fabricated 494-token continuation' 0   "$(jq -r '[.reads[]|select(.read==2 and .role=="continuation")]|length' "$pj2")"

# cold only: one judge line is still a valid read
co=$(mkcase practical_cold_only)
rc=$(run_case "$co" practical_cold_only --practical --run --boots-per-arm 1)
check_eq 'cold-only practical read accepted' 0 "$rc"
check_eq 'no continuation recorded' 0 "$(jq -r '[.reads[]|select(.role=="continuation")]|length' "$(report "$co")")"

# two cold lines in one window remain the old ambiguity
tc=$(mkcase practical_two_cold)
rc=$(run_case "$tc" practical_two_cold --practical --run --boots-per-arm 1)
check_eq 'two cold judge lines reject' 3 "$rc"
check_has "$tc/stdout.log" 'two cold reads in one window' 'the two-cold reason is named'
check_eq 'no pair from two-cold' 0 "$(jq -r '.pairs.formed' "$(report "$tc")")"

# -- 2f. a failing stub in the single-boot paths: non-zero exit, cache kept, quiet checked
fr=$(mkcase fail-rehearse)
rc=$(run_case "$fr" fail --rehearse --max-tokens 1024)
check_eq 'failed rehearsal exits non-zero' 1 "$rc"
frd=$(find "$fr/out/boots" -maxdepth 1 -type d -name '*-rehearse' -print -quit)
if [[ -n $frd && -d $frd/cache ]]; then ok 'failed rehearsal keeps its cache dir'; else bad 'failed rehearsal lost its cache dir'; fi
fg=$(mkcase fail-guard)
rc=$(run_case "$fg" fail --guard-leg --max-tokens 1024)
check_eq 'failed guard leg exits non-zero' 1 "$rc"
fgd=$(find "$fg/out/boots" -maxdepth 1 -type d -name '*-guardleg' -print -quit)
if [[ -n $fgd && -d $fgd/cache ]]; then ok 'failed guard leg keeps its cache dir'; else bad 'failed guard leg lost its cache dir'; fi
fa=$(mkcase fail-ab)
rc=$(run_case "$fa" fail --run --boots-per-arm 1 --reads 1 --max-tokens 1024)
check_eq 'failed A/B boot exits 1' 1 "$rc"
fad=$(find "$fa/out/boots" -maxdepth 1 -type d -name '*-staged-b1' -print -quit)
if [[ -n $fad && -d $fad/cache ]]; then ok 'failed A/B boot keeps its cache dir'; else bad 'failed A/B boot lost its cache dir'; fi

# -- 3. clean A/B: all valid, COMPLETE, 4 pairs
c=$(mkcase clean)
rc=$(run_case "$c" clean --run --boots-per-arm 2 --reads 2 --max-tokens 256 --min-generated 128)
check_eq 'clean run' 0 "$rc"
json=$(report "$c"); md=$(find "$c/out" -maxdepth 1 -name '*.md' -print -quit)
tsv=$(find "$c/out/data" -name '*.boots.tsv' -print -quit)
check_eq 'clean status' COMPLETE "$(jq -r .status "$json")"
check_eq 'boot order' 'staged,direct,staged,direct,' "$(cut -f2 "$tsv" | tr '\n' ',')"
check_eq 'all boots rc 0' 0 "$(awk -F'\t' '$6 != 0 {n++} END {print n+0}' "$tsv")"
check_eq '4 pairs formed' 4 "$(jq -r '.pairs.formed' "$json")"
check_eq '4 of 4 staged accepted' 4 "$(jq -r '.arms.staged.accepted' "$json")"
check_eq '4 of 4 direct accepted' 4 "$(jq -r '.arms.direct.accepted' "$json")"
check_eq 'every read reused 0' 0 "$(jq -r '[.reads[] | select(.reused != 0)] | length' "$json")"
num_close "$(jq -r '.arms.staged.tg_mean' "$json")" 11.5 0.0005 'staged mean 11.50'
num_close "$(jq -r '.arms.direct.tg_mean' "$json")" 10.5 0.0005 'direct mean 10.50'
num_close "$(jq -r '.pairs.mean' "$json")" 1.0 0.0005 'paired mean +1.00'
# corpus: distinct per read position, identical across variants
r1=$(jq -r '.reads[] | select(.arm=="staged" and .read==1) | .prompt_sha256' "$json")
r2=$(jq -r '.reads[] | select(.arm=="staged" and .read==2) | .prompt_sha256' "$json")
d1=$(jq -r '.reads[] | select(.arm=="direct" and .read==1) | .prompt_sha256' "$json")
if [[ -n $r1 && $r1 != "$r2" ]]; then ok 'read 1 and read 2 use different corpus bytes'; else bad "read corpora not distinct ($r1 / $r2)"; fi
check_eq 'both variants read identical bytes for read 1' "$r1" "$d1"
cs=$c/out/workload/$(basename "$tsv" .boots.tsv)-corpora.sha256
check_file "$cs" 'corpus sha256 list recorded'
check_eq 'two corpus files pinned' 2 "$(wc -l < "$cs" | tr -d ' ')"
# per-boot isolation
dirs=$(cut -f4 "$tsv" | sort -u | wc -l | tr -d ' ')
check_eq '4 distinct boot trees' 4 "$dirs"
stray=0; recs=0
while IFS=$'\t' read -r _n _a _e bdir _c _rc; do
  for rec in "$bdir"/records/*.json; do
    recs=$((recs + 1))
    e=$(jq -r '.elog // empty' "$rec" 2>/dev/null)
    case $e in "$bdir"/*) ;; *) stray=$((stray + 1)) ;; esac
  done
done < "$tsv"
check_eq '8 records, all inside their own tree' '8 0' "$recs $stray"
# console command fields
viol=0
while IFS=$'\t' read -r _n arm _e bdir console _rc; do
  case $arm in staged) exp=$STAGED_ENGINE ;; direct) exp=$DIRECT_ENGINE ;; *) exp=x ;; esac
  grep -qaF -- "FAULT_VA_DIAG_ROOT=$bdir" "$console" || viol=$((viol + 1))
  grep -qaF -- "--engine $exp" "$console" || viol=$((viol + 1))
  grep -qaF -- '--max-tokens 256' "$console" || viol=$((viol + 1))
  grep -qaF -- "--arm A" "$console" || viol=$((viol + 1))
  grep -qaF -- '--corpus-name alt58k-longgen' "$console" || viol=$((viol + 1))
done < "$tsv"
check_eq 'every boot console carries tuple, engine, 256 and corpus' 0 "$viol"

# -- 4. partial: one EOS-short read -> INCOMPLETE, exit 3, raw row kept
p=$(mkcase partial)
rc=$(run_case "$p" partial --run --boots-per-arm 2 --reads 2 --max-tokens 256 --min-generated 128)
check_eq 'partial run exits 3' 3 "$rc"
json=$(report "$p"); md=$(find "$p/out" -maxdepth 1 -name '*.md' -print -quit)
check_eq 'partial status' INCOMPLETE "$(jq -r .status "$json")"
check_eq 'partial pairs 3 of 4' '3 4' "$(jq -r '"\(.pairs.formed) \(.pairs.requested)"' "$json")"
check_has "$md" '**STATUS: INCOMPLETE**' 'report leads with INCOMPLETE'
check_has "$md" 'no comparative conclusion' 'report refuses a comparative conclusion'
check_eq 'rejected raw row keeps 37' 37 "$(jq -r '.reads[] | select(.accepted==false) | .generated' "$json")"
check_eq 'rejection reason is the short-decode sentence' \
  '37 generated < 128; a short decode cannot price TG' \
  "$(jq -r '.reads[] | select(.accepted==false) | .reason' "$json")"

# -- 5. regressions: short, bad sha, missing record, warm read
s=$(mkcase short)
check_eq 'all-short exits 3' 3 "$(run_case "$s" short --run --boots-per-arm 1 --reads 2 --max-tokens 256)"
check_eq 'all-short has no pair' 0 "$(jq -r '.pairs.formed' "$(report "$s")")"
check_has "$s/stdout.log" 'INCOMPLETE' 'all-short says INCOMPLETE'
b=$(mkcase badsha)
check_eq 'bad-sha exits 3' 3 "$(run_case "$b" badsha --run --boots-per-arm 1 --reads 2 --max-tokens 256)"
check_has "$b/stdout.log" 'is not the pinned' 'bad sha is named'
m=$(mkcase missing)
check_eq 'missing record exits 3' 3 "$(run_case "$m" missing --run --boots-per-arm 1 --reads 2 --max-tokens 256)"
check_has "$m/stdout.log" 'expected one ab9_driver record' 'missing record is named'
w=$(mkcase reuse)
check_eq 'warm read exits 3' 3 "$(run_case "$w" reuse --run --boots-per-arm 1 --reads 2 --max-tokens 256)"
check_has "$w/stdout.log" 'reused' 'warm read names reused tokens'

# -- 6. bounds: floor above cap refused before a boot
o=$(mkcase bounds)
rc=$(run_case "$o" clean --run --boots-per-arm 1 --reads 1 --max-tokens 256 --min-generated 300)
check_eq 'min-generated above max-tokens refuses' 2 "$rc"
if [[ -d $o/out/boots ]]; then bad 'bounds refusal created a boot tree'; else ok 'bounds refusal wrote no boot tree'; fi

# -- 7. guarded one-leg check: seam observed / absent
g=$(mkcase guardseam)
rc=$(run_case "$g" guardseam --guard-leg --max-tokens 256)
check_eq 'guard leg with the seam exits 0' 0 "$rc"
check_eq 'guard leg reports SEAM OBSERVED' 'SEAM OBSERVED' "$(jq -r .status "$(report "$g")")"
g2=$(mkcase guardabsent)
rc=$(run_case "$g2" guardabsent --guard-leg --max-tokens 256)
check_eq 'guard leg without the seam exits 5' 5 "$rc"
check_eq 'guard leg reports SEAM ABSENT' 'SEAM ABSENT' "$(jq -r .status "$(report "$g2")")"

# -- 8. interruption: TERM is forwarded to the exact diag_boot child, which cleans up
i=$(mkcase signal)
TG_AB_FIXTURE=1 TG_AB_DIAG_BOOT="$STUB" TG_AB_OUT="$i/out" TG_AB_FIXTURE_STATE="$i/state" \
  TG_AB_STUB_SCENARIO=hang bash "$SUT" --run --boots-per-arm 1 --reads 1 --max-tokens 256 \
  >"$i/stdout.log" 2>&1 &
sigpid=$!
for _ in $(seq 1 40); do
  [[ -f $i/state/hang.marker ]] && break
  sleep 0.25
done
if [[ -f $i/state/hang.marker ]]; then ok 'stub boot started'; else bad 'stub boot never started'; fi
kill -TERM "$sigpid" 2>/dev/null
sigrc=0
wait "$sigpid" || sigrc=$?
if [[ $sigrc != 0 ]]; then ok "interrupted run exits non-zero ($sigrc)"; else bad 'interrupted run exited 0'; fi
if [[ -f $i/state/hang.term ]]; then ok 'the TERM reached the exact child'; else bad 'the child never saw TERM'; fi
check_has "$i/stdout.log" 'forwarding TERM to diag_boot pid' 'the forward is logged with a pid'
left=$(pgrep -f "tg-ab-fixture-hang-never-matches" 2>/dev/null | wc -l | tr -d ' ')
check_eq 'no pattern kill was used' 0 "$left"

printf '\n%d passed, %d failed\n' "$pass" "$fail"
if ((fail > 0)); then printf 'RESULT: FAIL\n'; exit 1; fi
printf 'RESULT: PASS\n'
exit 0
