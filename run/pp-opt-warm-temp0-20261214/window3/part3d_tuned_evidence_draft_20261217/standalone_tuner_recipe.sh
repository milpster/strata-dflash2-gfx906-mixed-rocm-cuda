#!/usr/bin/env bash
set -u
set -o pipefail

fail() { printf '%s\n' "$*" >&2; exit 2; }
[[ $# == 5 && ":APPROVED" == ":${PART3D_STANDALONE_WINDOW:-}" ]] ||
  fail 'requires an approved standalone window: bash standalone_tuner_recipe.sh ABS_BINARY SHA256 OBSERVED_T EXPECTED_ID NEW_LOG'
binary=$1
expected_sha=$2
t=$3
id=$4
log=$5
[[ "$binary" == /* && -f "$binary" && -x "$binary" ]] || fail 'selected-case tuner binary missing or invalid'
[[ "$expected_sha" =~ ^[0-9a-f]{64}$ && "$t" =~ ^[1-9][0-9]{0,9}$ && "$id" =~ ^-?[0-9]{1,10}$ ]] ||
  fail 'invalid sha, T or solution ID'
[[ "$log" == /* && ! -e "$log" && ! -L "$log" ]] || fail 'log must be a fresh absolute file'
digest=$(sha256sum -- "$binary") || fail 'cannot hash tuner'
[[ "${digest%% *}" == "$expected_sha" ]] || fail 'tuner digest mismatch'
local_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P) || fail 'cannot resolve recipe directory'
python3 -B -c 'from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
import part3d_evidence as proof
buckets, _, _ = proof.read_table(Path("/mnt/srcds/Strata/tuning/gfx906-down-dense-v1.txt"))
t, selected = map(int, sys.argv[2:])
if not 1 <= t <= 2147483647 or proof.nearest(buckets, t)[1] != selected:
    sys.exit("expected ID is not the nearest tuned row for observed T")' "$local_dir" "$t" "$id" || fail 'bad pinned-table case'
(set -C; : > "$log") || fail 'cannot reserve a fresh log'
export LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib
export HSA_OVERRIDE_GFX_VERSION=9.0.6
export STRATA_PREFILL_ATOMICS=not_allowed
set +e
"$binary" --case "$t,2560,640,2560" --selected-solution "$id" 2>&1 | tee -a -- "$log"
codes=("${PIPESTATUS[@]}")
printf 'tuner_exit=%s tee_exit=%s\n' "${codes[0]}" "${codes[1]}" >&2
(( codes[0] == 0 )) || exit "${codes[0]}"
(( codes[1] == 0 )) || exit "${codes[1]}"
expected="selected T=$t N=2560 K=640 ldy=2560 ldc=5120 solution=$id atomics=not_allowed "
[[ $(grep -Fc -- "meta device_arch=gfx906 rocblas_version=4.1.0.cefa4a9b-dirty shapes=1 " "$log") == 1 ]] ||
  fail 'missing exact device/version metadata'
[[ $(grep -F -- "$expected" "$log" | grep -cE 'padding_writes=0 ok$') == 1 ]] || fail 'missing selected-case result'
