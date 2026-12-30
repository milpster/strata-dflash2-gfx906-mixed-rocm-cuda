#!/bin/sh
set -u
R=/mnt/srcds/land-nemochonk/merge
L=$R/out/window_binaries_20261230_wave3_build5
B=$L/standalone_gfx906_build
export PATH=/opt/rocm-6.1.0/bin:$PATH
t0=$(date +%s)
taskset -c 0-7 nice -n 10 cmake --build "$B" -j 6 --target strata-nemochonk -- -k 0 > "$L/build.log" 2>&1
e=$?
t1=$(date +%s)
{
  echo "BUILD_TARGET=strata-nemochonk BUILD_EXIT=$e WALL_S=$((t1-t0))"
  echo "BUILD_INVOCATION: cmake --build out/window_binaries_20261230_wave3_build5/standalone_gfx906_build -j 6 --target strata-nemochonk -- -k 0 (taskset -c 0-7 nice -n 10)"
} > "$L/build.status"
exit $e
