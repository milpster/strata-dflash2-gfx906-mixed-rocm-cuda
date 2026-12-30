#!/bin/sh
set -e
ROOT=/mnt/srcds/land-nemochonk/merge
OUT=$ROOT/run/phase_timer_level_test
mkdir -p "$OUT"
sed -n '1,93p' "$ROOT/engine/src/nemochonk/nc_engine.cu" > "$OUT/head.txt"
{
  echo '#include <algorithm>'
  echo '#include <cstdio>'
  echo '#include <cstdlib>'
  echo '#include <string>'
  sed -n '/^static int nc_stream_stats_level/,/^}/p' "$ROOT/engine/src/nemochonk/nc_engine.cu"
  echo 'int main(int argc, char** argv) { (void)argc; (void)argv; std::printf("%d\n", nc_stream_stats_level()); return 0; }'
} > "$OUT/level_test.cpp"
/usr/bin/g++ -O0 -std=c++20 -o "$OUT/level_test" "$OUT/level_test.cpp"
for v in "" "0" "1" "2" "3" "7" "10" " 2 " ">=3" "abc" "yes" "3x" "-1"; do
  printf '%-6s -> ' "[$v]"
  STRATA_NC_STREAM_STATS="$v" "$OUT/level_test" 2>&1 | tr '\n' '|'
  echo
done
printf 'unset  -> '
env -u STRATA_NC_STREAM_STATS "$OUT/level_test"
echo "probe-below-level:"
STRATA_NC_STREAM_STATS=1 STRATA_NC_MOE_PROBE=12 "$OUT/level_test"
echo "probe-at-level:"
STRATA_NC_STREAM_STATS=2 STRATA_NC_MOE_PROBE=12 "$OUT/level_test"
