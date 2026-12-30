#!/bin/sh
set -u
cd /mnt/srcds/land-nemochonk/merge
D=out/window_binaries_20261231_wave4_build6
for f in configure.sh build.sh build_unit_test.sh; do
  sed 's#out/window_binaries_20261231_wave4_build6#out/window_binaries_20261230_wave3_build5#g' "$D/$f" > "$D/normalise_check/$f"
  a=$(sha256sum "$D/normalise_check/$f" | cut -d" " -f1)
  b=$(sha256sum "out/window_binaries_20261230_wave3_build5/$f" | cut -d" " -f1)
  if [ "$a" = "$b" ]; then v=MATCH; else v=DIFF; fi
  echo "$f normalised=$a build5=$b $v"
done
echo "build6 script shas:"
sha256sum "$D/configure.sh" "$D/build.sh" "$D/build_unit_test.sh"
echo "build5 script shas:"
sha256sum out/window_binaries_20261230_wave3_build5/configure.sh out/window_binaries_20261230_wave3_build5/build.sh out/window_binaries_20261230_wave3_build5/build_unit_test.sh
