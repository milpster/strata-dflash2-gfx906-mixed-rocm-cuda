#!/usr/bin/env bash
# test_tg_ab.sh - CPU-only fixture for bench/fault-va/tg_ab.sh.
#
# Why: the first fixture run lived in /tmp and its assertions were shell one-liners in a
# transcript. This persists the stub and the checks under the project so a reviewer can rerun
# them. It boots nothing, queries no GPU, touches no port or socket, and signals nothing.
#
# The subject is pinned. A different tg_ab.sh aborts the suite before any case, because every
# assertion here describes THAT file:
#   path   bench/fault-va/tg_ab.sh
#   sha256 49c1c33e457a23f13087307762a2e242b4a70fcb9cea45b3eb70ccc1692f86b3
#   commit cfb5c4171279c8dc729e77f55f75fde778225dcc
#
# Usage: test_tg_ab.sh [--dir DIR]   (default: bench/fault-va/out/test-tg-ab)
# Exit: 0 every check passed, 1 anything failed or an acceptance gap was recorded (printed RED).
#       A RED line is evidence for the oracle, not a licence to patch the subject.
set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SUT=$HERE/tg_ab.sh
STUB=$HERE/fixtures/tg_ab_stub_boot.sh
SUT_SHA=49c1c33e457a23f13087307762a2e242b4a70fcb9cea45b3eb70ccc1692f86b3
SUT_COMMIT=cfb5c4171279c8dc729e77f55f75fde778225dcc
STAGED_ENGINE=/mnt/srcds/Strata-wt-helper-ipc/build-906/strata
DIRECT_ENGINE=/mnt/srcds/Strata-wt-prefix/build-906-prefix/strata
ROOT=$HERE/out/test-tg-ab
if [[ ${1:-} == --dir ]]; then ROOT=${2:?--dir needs a path}; fi

pass=0
fail=0
red=0
ok()  { pass=$((pass + 1)); printf 'PASS  %s\n' "$*"; }
bad() { fail=$((fail + 1)); printf 'FAIL  %s\n' "$*"; }
gap() { red=$((red + 1)); printf 'RED   %s\n' "$*"; }

check_rc() {  # $1 name, $2 wanted, $3 got
  if [[ $3 == "$2" ]]; then ok "$1 (exit $3)"; else bad "$1 (exit $3, wanted $2)"; fi
}
check_file() {  # $1 path, $2 name
  if [[ -s $1 ]]; then ok "$2"; else bad "$2 ($1 missing or empty)"; fi
}
check_has() {  # $1 file, $2 needle, $3 name
  if grep -qaF -- "$2" "$1"; then ok "$3"; else bad "$3 (no '$2' in $1)"; fi
}
num_close() {  # $1 got, $2 wanted, $3 tolerance, $4 name
  if awk -v a="$1" -v b="$2" -v e="${3:-0.0006}" 'BEGIN { d = a - b; if (d < 0) d = -d; exit !(d <= e) }'; then
    ok "$4 ($1)"
  else
    bad "$4 (got $1, wanted $2)"
  fi
}

printf 'tg_ab fixture: subject %s\n' "$SUT"
command -v jq >/dev/null 2>&1 || { printf 'FAIL  jq is required\n'; exit 1; }
[[ -f $STUB ]] || { printf 'FAIL  stub missing: %s\n' "$STUB"; exit 1; }
[[ $STUB == /* ]] || { printf 'FAIL  stub path is not absolute: %s\n' "$STUB"; exit 1; }

got=$(sha256sum -- "$SUT" | cut -d' ' -f1)
if [[ $got != "$SUT_SHA" ]]; then
  bad "tg_ab.sh sha256 is $got, not the reviewed $SUT_SHA; assertions do not apply"
  printf '\nRESULT: FAIL (subject changed; no case run)\n'
  exit 1
fi
ok 'tg_ab.sh is the reviewed file (sha256 49c1c33e...)'
cid=$(git -C "$HERE" log -1 --format=%H -- "$SUT")
check_has <(printf '%s\n' "$cid") "$SUT_COMMIT" 'tg_ab.sh is the reviewed commit cfb5c41712'

rm -rf -- "$ROOT"
mkdir -p -- "$ROOT"

# ---- 1. the fixture hook is refused without TG_AB_FIXTURE=1 (no boot, no output tree)
h=$ROOT/hook
mkdir -p "$h"
rc=0
TG_AB_DIAG_BOOT="$STUB" TG_AB_OUT="$h/out" bash "$SUT" --dry-run >"$h/stdout.log" 2>&1 || rc=$?
check_rc 'fixture hook without TG_AB_FIXTURE=1 refused' 2 "$rc"
check_has "$h/stdout.log" 'fixture hook' 'refusal names the fixture hook'
if [[ -e $h/out ]]; then bad 'hook refusal still created an output tree'; else ok 'hook refusal wrote nothing'; fi

# ---- 2. --dry-run writes only the skeleton and creates no boot tree
d=$ROOT/dry
mkdir -p "$d"
rc=0
TG_AB_OUT="$d/out" bash "$SUT" --dry-run >"$d/stdout.log" 2>&1 || rc=$?
check_rc 'dry run' 0 "$rc"
md=$(find "$d/out" -maxdepth 1 -name '*-dryrun.md' -print -quit)
json=$(find "$d/out" -maxdepth 1 -name '*-dryrun.json' -print -quit)
check_file "$md" 'dry run wrote the summary skeleton (.md)'
check_file "$json" 'dry run wrote the summary skeleton (.json)'
check_has "$md" '--max-tokens 256' 'skeleton commands carry --max-tokens 256'
check_has "$md" "$STAGED_ENGINE" 'skeleton names the staged engine'
check_has "$md" "$DIRECT_ENGINE" 'skeleton names the direct engine'
if [[ ! -d $d/out/boots && ! -d $d/out/logs && ! -d $d/out/data ]]; then
  ok 'dry run created no boots/, logs/ or data/ tree'
else
  bad 'dry run created a boot tree'
fi
if grep -qaF -- '--run' "$md"; then ok 'skeleton shows the --run commands it would execute'; else bad 'skeleton shows no --run command'; fi
ncmd=$(grep -caF 'diag_boot.sh --run' "$md")
if [[ $ncmd == 4 ]]; then ok 'dry run plans 4 commands (2 boots per arm)'; else bad "dry run plans $ncmd commands, wanted 4"; fi
if grep -qaF -- '--arm A --reads 2 --max-tokens 256' "$md" \
   && grep -qaF -- '--arm B --reads 2 --max-tokens 256' "$md"; then
  ok 'planned commands carry --arm A/B, --reads 2 and --max-tokens 256'
else
  bad 'planned commands are missing an arm, --reads or --max-tokens flag'
fi

# ---- 3. the happy fixture: interleaved order, per-arm means, pairs, EOS-short exclusion
run_case() {  # $1 dir, $2 scenario, rest passed to tg_ab.sh; prints the exit status
  local dir=$1 scen=$2
  shift 2
  local rc=0
  TG_AB_FIXTURE=1 TG_AB_DIAG_BOOT="$STUB" TG_AB_OUT="$dir/out" \
    TG_AB_FIXTURE_STATE="$dir/state" TG_AB_STUB_SCENARIO="$scen" \
    bash "$SUT" "$@" >"$dir/stdout.log" 2>&1 || rc=$?
  printf '%s' "$rc"
}

h=$ROOT/happy
mkdir -p "$h"
rc=$(run_case "$h" happy --run --boots-per-arm 2 --reads 2 --max-tokens 256)
check_rc 'happy fixture run' 0 "$rc"
json=$(find "$h/out" -maxdepth 1 -name '*.json' -print -quit)
md=$(find "$h/out" -maxdepth 1 -name '*.md' -print -quit)
tsv=$(find "$h/out/data" -name '*.boots.tsv' -print -quit)
check_file "$json" 'happy run wrote the JSON report'
check_file "$md" 'happy run wrote the Markdown report'
check_file "$tsv" 'happy run wrote the boot ledger'

order=$(cut -f2 "$tsv" | tr '\n' ',')
if [[ $order == 'staged,direct,staged,direct,' ]]; then
  ok 'arms interleaved staged,direct,staged,direct'
else
  bad "arm order is $order"
fi
badrc=$(awk -F'\t' '$6 != 0 { n++ } END { print n + 0 }' "$tsv")
if [[ $badrc == 0 ]]; then ok 'all 4 boots report rc 0'; else bad "$badrc boot(s) reported a non-zero rc"; fi

# each boot's own console: the intended engine, the 256 flag, and its own diag root
viol=0
while IFS=$'\t' read -r _n arm _engine bdir console _rc; do
  case $arm in
    staged) exp=$STAGED_ENGINE; letter=A ;;
    direct) exp=$DIRECT_ENGINE; letter=B ;;
    *) exp=unknown; letter='?' ;;
  esac
  grep -qaF -- "FAULT_VA_DIAG_ROOT=$bdir" "$console" || viol=$((viol + 1))
  grep -qaF -- "--engine $exp" "$console" || viol=$((viol + 1))
  grep -qaF -- '--max-tokens 256' "$console" || viol=$((viol + 1))
  grep -qaF -- "--reads 2" "$console" || viol=$((viol + 1))
  grep -qaF -- "--arm $letter" "$console" || viol=$((viol + 1))
done < "$tsv"
if [[ $viol == 0 ]]; then
  ok 'every boot command names its own diag root, its arm engine, --arm A/B, --reads 2, --max-tokens 256'
else
  bad "$viol boot-command field(s) missing from the consoles"
fi

# artefact isolation: 4 distinct boot trees, every record's elog inside its own tree
ndirs=$(cut -f4 "$tsv" | sort -u | wc -l | tr -d ' ')
if [[ $ndirs == 4 ]]; then ok 'four distinct per-boot diag trees'; else bad "$ndirs distinct boot trees, wanted 4"; fi
recs=0
stray=0
while IFS=$'\t' read -r _n _arm _engine bdir _console _rc; do
  for rec in "$bdir"/records/*.json; do
    recs=$((recs + 1))
    e=$(jq -r '.elog // empty' "$rec" 2>/dev/null)
    case $e in
      "$bdir"/*) ;;
      *) stray=$((stray + 1)) ;;
    esac
  done
done < "$tsv"
if [[ $recs == 8 && $stray == 0 ]]; then
  ok 'all 8 records resolve their engine log inside their own boot tree'
else
  bad "$recs records, $stray pointing outside their boot tree"
fi

check_has "$md" 'staged: 4 of 4 reads accepted' 'staged arm: 4 of 4 accepted'
check_has "$md" 'direct: 3 of 4 reads accepted' 'direct arm: 3 of 4 accepted'
check_has "$md" 'TG mean 11.9 tok/s' 'staged TG mean is 11.90'
check_has "$md" 'TG mean 11.52 tok/s' 'direct TG mean is 11.52'
check_has "$md" '37 generated < 64; an EOS-short decode cannot price TG' 'the 37-token read is named with the EOS-short reason'
check_has "$md" 'pair 2/2: direct rejected' 'pair 2/2 is reported not formed'

mean=$(jq -r '.arms.staged.tg_mean' "$json")
num_close "$mean" 11.9 0.0005 'staged mean from the JSON is 11.90'
mean=$(jq -r '.arms.direct.tg_mean' "$json")
num_close "$mean" 11.5166666667 0.0005 'direct mean from the JSON excludes the 37-token read'
acc=$(jq -r '.arms.direct.accepted' "$json")
if [[ $acc == 3 ]]; then ok 'direct accepted count is 3'; else bad "direct accepted count is $acc"; fi
gen=$(jq -r '.arms.direct.rejected[0].generated' "$json")
if [[ $gen == 37 ]]; then ok 'the rejected read generated 37 tokens'; else bad "rejected generated $gen"; fi
reason=$(jq -r '.arms.direct.rejected[0].reason' "$json")
if [[ $reason == '37 generated < 64; an EOS-short decode cannot price TG' ]]; then
  ok 'the rejection reason is exactly the EOS-short sentence'
else
  bad "rejection reason is '$reason'"
fi
np=$(jq -r '.pairs.n' "$json")
if [[ $np == 3 ]]; then ok '3 pairs formed (the EOS-short pair is excluded)'; else bad "$np pairs, wanted 3"; fi
num_close "$(jq -r '.pairs.pairs[0].delta' "$json")" 0.6 1e-9 'pair 1/1 delta is +0.60'
num_close "$(jq -r '.pairs.pairs[1].delta' "$json")" 0.6 1e-9 'pair 1/2 delta is +0.60'
num_close "$(jq -r '.pairs.pairs[2].delta' "$json")" 0.55 1e-9 'pair 2/1 delta is +0.55'
num_close "$(jq -r '.pairs.mean' "$json")" 0.5833333333 1e-6 'paired mean is +0.58'
num_close "$(jq -r '.pairs.spread' "$json")" 0.05 1e-6 'paired spread is 0.05'
nf=$(jq -r '.pairs.not_formed | length' "$json")
if [[ $nf == 1 ]]; then ok 'one pair is listed as not formed'; else bad "$nf not-formed pairs, wanted 1"; fi
why=$(jq -r '.pairs.not_formed[0].why' "$json")
case $why in
  'direct rejected: 37 generated < 64'*) ok 'the unformed pair names the direct EOS-short read' ;;
  *) bad "unformed pair reason is '$why'" ;;
esac
check_has "$h/stdout.log" 'pairs formed: 3' 'the run reports 3 pairs formed'

# Acceptance gap: the run above excluded one read by design, yet still exits 0 and says "ok".
# Record it; do not edit the subject while it is under review.
if [[ $rc == 0 && $acc == 3 ]]; then
  gap 'a partially rejected run still exits 0 and prints "ok" (3 of 4 pairs); the report names the gap but the status reads complete'
fi

# ---- 4. all reads EOS-short: no pair, a clean failure (exit 1), never a silent success
s=$ROOT/short
mkdir -p "$s"
rc=$(run_case "$s" short --run --boots-per-arm 2 --reads 2 --max-tokens 256)
check_rc 'all-short run' 1 "$rc"
json=$(find "$s/out" -maxdepth 1 -name '*.json' -print -quit)
check_file "$json" 'all-short run still wrote a report'
np=$(jq -r '.pairs.n' "$json")
if [[ $np == 0 ]]; then ok 'all-short run formed no pair'; else bad "all-short run formed $np pair(s)"; fi
nr=$(jq -r '.arms.staged.rejected | length' "$json")
if [[ $nr == 4 ]]; then ok 'all 4 staged reads are rejected'; else bad "$nr staged rejections, wanted 4"; fi
check_has "$s/stdout.log" 'FAILED: no pair could be formed' 'all-short run fails loudly instead of reporting a rate'

# ---- 5. wrong engine provenance: every read rejected, exit 1
b=$ROOT/badsha
mkdir -p "$b"
rc=$(run_case "$b" badsha --run --boots-per-arm 2 --reads 2 --max-tokens 256)
check_rc 'bad-sha run' 1 "$rc"
json=$(find "$b/out" -maxdepth 1 -name '*.json' -print -quit)
np=$(jq -r '.pairs.n' "$json")
if [[ $np == 0 ]]; then ok 'bad-sha run formed no pair'; else bad "bad-sha run formed $np pair(s)"; fi
check_has "$b/out"/*.md 'is not the pinned staged build' 'the rejection names the wrong engine sha256'

# ---- 6. a missing driver record is rejected as an artefact failure, not parsed as a rate
m=$ROOT/missing
mkdir -p "$m"
rc=$(run_case "$m" missing --run --boots-per-arm 2 --reads 2 --max-tokens 256)
check_rc 'missing-record run' 1 "$rc"
json=$(find "$m/out" -maxdepth 1 -name '*.json' -print -quit)
check_has "$m/out"/*.md 'expected one ab9_driver record' 'a missing record is named, not guessed'

printf '\n%d passed, %d failed, %d acceptance gap(s)\n' "$pass" "$fail" "$red"
if ((fail > 0)); then
  printf 'RESULT: FAIL\n'
  exit 1
fi
if ((red > 0)); then
  printf 'RESULT: PASS WITH ACCEPTANCE GAP (see RED above; subject unchanged)\n'
  exit 1
fi
printf 'RESULT: PASS\n'
exit 0
