#!/bin/sh
set -u
R=/mnt/srcds/land-nemochonk/merge
L=$R/out/window_binaries_20261231_wave4_build6
B=$L/standalone_gfx906_build
export PATH=/opt/rocm-6.1.0/bin:$PATH
t0=$(date +%s)
taskset -c 0-7 nice -n 10 cmake --build "$B" -j 6 --target nc_unit_test -- -k 0 > "$L/build_unit_test.log" 2>&1
e=$?
t1=$(date +%s)
{
  echo "BUILD_TARGET=nc_unit_test BUILD_EXIT=$e WALL_S=$((t1-t0))"
} > "$L/build_unit_test.status"
exit $e
