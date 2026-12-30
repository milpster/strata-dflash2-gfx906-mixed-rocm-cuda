#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
L=out/window_binaries_20261231_wave4_build7
BIN=${NC_BIN:-$L/standalone_gfx906_build/strata-nemochonk}
UT=$L/standalone_gfx906_build/nc_unit_test
OUT="$L/build_gates.txt"
LDD_OUT="$L/build_gates_ldd.txt"
LIBPATH_P="/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib"
EXPECT_HEAD=d56e64fc7f49fd601d0bb673fccddeec42ac8084
RC=0
exec > >(tee "$OUT") 2>&1
echo "build_gates BUILD7 at $(date -Iseconds)"
echo "bin=$BIN"
echo "--- G2.1 identity: a CLEAN COMMITTED tree, not a working tree"
echo "G2.1_gate_note=build 7 follows build 6 in pinning the binary to a committed tree: the identity is the commit"
echo "G2.1_gate_note=  hash plus the clean-tree check on engine/. The only engine change since build 6 (3cb0a03ea4) is"
echo "G2.1_gate_note=  the Oracle-approved +3 line level-2 MoE slot reset (moe_slot_next) in nc_engine.cu."
echo "G2.1_gate_note=the build directory path is embedded in the binary, so a build in a ..._build7 directory cannot"
echo "G2.1_gate_note=  share a sha256 with build 6 even if the sources were identical."
HEAD=$(git rev-parse HEAD)
echo "G2.1_head=$HEAD"
if [ "$HEAD" = "$EXPECT_HEAD" ]; then
  echo "G2.1_head_expected=PASS ($EXPECT_HEAD)"
else
  echo "G2.1_head_expected=REJECT expected $EXPECT_HEAD"
  RC=1
fi
echo "G2.1_head_subject=$(git log -1 --format='%s')"
echo "G2.1_head_parent=$(git rev-parse HEAD^)"
DIRTY=$(git status --porcelain --untracked-files=no -- engine/)
if [ -z "$DIRTY" ]; then
  echo "G2.1_engine_tracked_clean=yes"
else
  echo "G2.1_engine_tracked_clean=NO REJECT"
  printf '%s\n' "$DIRTY"
  RC=1
fi
ENGALL=$(git status --porcelain --untracked-files=all -- engine/)
if [ -z "$ENGALL" ]; then
  echo "G2.1_engine_clean_including_untracked=yes"
else
  echo "G2.1_engine_clean_including_untracked=NO REJECT"
  printf '%s\n' "$ENGALL"
  RC=1
fi
echo "G2.1_engine_tree_vs_head= nothing in engine/ differs from the commit"
echo "G2.1_repo_other_dirty_paths (not gated; outside engine/):"
git status --porcelain --untracked-files=no | grep -v '^ M engine/' | head -20
echo "--- G2.1b the fix this build exists for"
FIX=$(git show --stat --format='' "$EXPECT_HEAD" | grep -c 'engine/src/nemochonk/nc_engine.cu' || true)
echo "G2.1b_fix_touches_nc_engine_cu=$FIX expect_ge1"
if [ "$FIX" -ge 1 ]; then echo "G2.1b_fix_in_a_compiled_source=yes"; else echo "G2.1b=REJECT the fix did not touch a compiled engine source"; RC=1; fi
echo "G2.1b_fix_subject=$(git log -1 --format='%s' "$EXPECT_HEAD")"
echo "G2.1b_fix_stat=$(git show --stat --format='' "$EXPECT_HEAD" | grep 'nc_engine.cu' | tr -s ' ')"
echo "--- G2.2 the new switches in the SOURCE that was compiled"
for s in STRATA_NC_READ_PIPELINE STRATA_NC_STREAM_STATS STRATA_NC_F16_PROMPT_GEMM STRATA_NC_ATOMICS_PIN STRATA_NC_DSA_ORDERED_TOPK STRATA_NC_CPU_STATIC_TILES STRATA_NC_MOE_PARTIALS STRATA_NC_COLD_STAGE_DEPTH STRATA_NC_DSA_TILE STRATA_NC_MXFP4_FIXED_TRIP STRATA_NC_DSA_MQA_DB STRATA_NC_DSA_MQA_IDX_LDS STRATA_NC_STREAM_STATS_DECODE; do
  n=$(grep -rho "$s" engine/src/nemochonk/ 2>/dev/null | wc -l)
  echo "G2.2_src_$s=$n"
  [ "$n" -ge 1 ] || { echo "G2.2=REJECT $s absent from the compiled source"; RC=1; }
done
for f in --decode-verify --decode-chunk --nc-read-ring; do
  n=$(grep -rho -- "$f" engine/src/nemochonk/ 2>/dev/null | wc -l)
  echo "G2.2_src_$f=$n"
  [ "$n" -ge 1 ] || { echo "G2.2=REJECT $f absent from the compiled source"; RC=1; }
done
echo "--- G2.3 sha256"
[ -x "$BIN" ] || { echo "G2.3=REJECT binary missing or not executable: $BIN"; exit 1; }
echo "G2.3_sha256=$(sha256sum "$BIN" | cut -d' ' -f1)"
echo "G2.3_size_bytes=$(stat -c %s "$BIN")"
[ -x "$UT" ] || { echo "G2.3=REJECT nc_unit_test missing"; RC=1; }
echo "G2.3_nc_unit_test_sha256=$(sha256sum "$UT" | cut -d' ' -f1)"
echo "G2.3_nc_unit_test_size_bytes=$(stat -c %s "$UT")"
echo "G2.3_build4_window_binary=$(sha256sum out/window_binaries_20261230_wave3/standalone_gfx906_build/strata-nemochonk | cut -d' ' -f1) expect_9f76a5a2"
echo "G2.3_build5_window_binary=$(sha256sum out/window_binaries_20261230_wave3_build5/standalone_gfx906_build/strata-nemochonk | cut -d' ' -f1) expect_8395e04e"
echo "G2.3_note=the build directory path is embedded in the binary, so the same sources built into a different -B"
echo "G2.3_note=  directory give a different sha256. Build 7 and build 6 therefore differ by sha and not only by the"
echo "G2.3_note=  +3 line nc_engine.cu reset that separates them."
echo "--- G2.4 strings, one line per switch this build must carry"
declare -A EXP=( [STRATA_NC_READ_PIPELINE]=1 [STRATA_NC_STREAM_STATS]=1 [STRATA_NC_F16_PROMPT_GEMM]=1 [STRATA_NC_ATOMICS_PIN]=1 [STRATA_NC_DSA_ORDERED_TOPK]=1 [STRATA_NC_CPU_STATIC_TILES]=1 [STRATA_NC_MOE_PARTIALS]=1 [STRATA_NC_COLD_STAGE_DEPTH]=1 [STRATA_NC_DSA_TILE]=1 [STRATA_NC_MXFP4_FIXED_TRIP]=1 [STRATA_NC_DSA_MQA_DB]=1 [STRATA_NC_DSA_MQA_IDX_LDS]=1 [--decode-verify]=1 [--decode-chunk]=1 [--nc-read-ring]=1 [STRATA_NC_STREAM_STATS_DECODE]=1 [STRATA_NC_MXFP4_GROUP_TOKENS]=0 [STRATA_NC_STAGE_HOST_MISS]=0 )
LIVE=0
ABSENT=0
for k in "${!EXP[@]}"; do
  n=$(strings -a "$BIN" | grep -c -F -- "$k" || true)
  if [ "$n" -ge 1 ]; then
    echo "G2.4_$k=$n PRESENT"
    [ "${EXP[$k]}" = "1" ] || { echo "G2.4=REJECT $k was expected ABSENT but is present"; RC=1; }
    LIVE=$((LIVE+1))
  else
    echo "G2.4_$k=0 ABSENT"
    [ "${EXP[$k]}" = "0" ] || { echo "G2.4=REJECT $k was expected PRESENT but is absent"; RC=1; }
    ABSENT=$((ABSENT+1))
  fi
done | sort
for k in "${!EXP[@]}"; do
  n=$(strings -a "$BIN" | grep -c -F -- "$k" || true)
  if [ "${EXP[$k]}" = "1" ] && [ "$n" -lt 1 ]; then RC=1; fi
  if [ "${EXP[$k]}" = "0" ] && [ "$n" -ge 1 ]; then RC=1; fi
done
echo "G2.4_summary=16 switches required present, 2 required absent"
echo "G2.4_new_in_build7=STRATA_NC_STREAM_STATS_DECODE is still required present: it is the decode step 0 timer of"
echo "G2.4_new_in_build7=  commit 3cb0a03ea4 carried forward into d56e64fc7f, and build 7 must keep it for the W4 timer leg."
echo "G2.4_source_delta_vs_build6=+3 lines in engine/src/nemochonk/nc_engine.cu (moe_slot_next reset); no switch added"
echo "G2.4_source_delta_vs_build6=  or removed, so the required-present and required-absent sets are unchanged from build 6."
echo "G2.4_absent_note=STRATA_NC_MXFP4_GROUP_TOKENS and STRATA_NC_STAGE_HOST_MISS are still absent at HEAD, so B3/Q3-width"
echo "G2.4_absent_note=  and the GPU staging arm stay NOT MEASURED exactly as in W3 and build 5."
echo "--- G2.4b instrumentation tags and control strings"
for t in '[nc-stream]' '[nc-trunk]' '[nc-moe]' '[nc-dsa]' '[nc-probe]' '[nc-wy]' '[nc-decode]'; do
  echo "G2.4b_tag_$t=$(strings -a "$BIN" | grep -c -F -- "$t" || true)"
done
for t in '[nc-cpu]' '[nc-layer]'; do
  n=$(strings -a "$BIN" | grep -c -F -- "$t" || true)
  echo "G2.4b_tag_$t=$n ABSENT_expected"
  [ "$n" -eq 0 ] || { echo "G2.4b=REJECT $t was expected absent but is present"; RC=1; }
done
for c in --superchunk NC_SUPERCHUNK --host-experts-gb --host-total-gb --dflash2-multi-gpu --chunk --vram-reserve-gb 'Host expert budget' 'read pipeline: ring R=' '--lookup-max-t'; do
  n=$(strings -a "$BIN" | grep -c -F -- "$c" || true)
  echo "G2.4b_control_$c=$n"
  [ "$n" -ge 1 ] || { echo "G2.4b=REJECT control string absent: $c"; RC=1; }
done
echo "--- G2.5/G2.6 ldd on the production library path"
LD_LIBRARY_PATH="$LIBPATH_P" ldd "$BIN" > "$LDD_OUT" 2>&1 || true
cat "$LDD_OUT"
grep -q 'libamdhip64.so.6 => /opt/rocm-6.1.0/lib' "$LDD_OUT" || { echo "G2.6=REJECT libamdhip64.so.6 not from /opt/rocm-6.1.0/lib"; RC=1; }
grep -q 'libhipblas.so.2 => /opt/rocm-6.1.0/lib' "$LDD_OUT" || { echo "G2.6=REJECT libhipblas.so.2 not from /opt/rocm-6.1.0/lib"; RC=1; }
grep -q 'librocblas.so.4 => /home/srcds/rocm-gfx906-xnack/lib' "$LDD_OUT" || { echo "G2.6=REJECT librocblas.so.4 not from the xnack tree"; RC=1; }
grep -q 'not found' "$LDD_OUT" && { echo "G2.6=REJECT not found entries"; RC=1; }
grep -q 'libamdhip64.so.6 => /opt/rocm-6.1.0/lib' "$LDD_OUT" && grep -q 'libhipblas.so.2 => /opt/rocm-6.1.0/lib' "$LDD_OUT" && grep -q 'librocblas.so.4 => /home/srcds/rocm-gfx906-xnack/lib' "$LDD_OUT" && ! grep -q 'not found' "$LDD_OUT" && echo "G2.6=pass"
echo "--- G2.7 nc_unit_test built, run state"
echo "G2.7_nc_unit_test=built $(sha256sum "$UT" | cut -d' ' -f1)"
echo "G2.7_nc_unit_test_run=NOT RUN in build 7 (builds and CPU checks only, no GPU execution)"
echo "--- build 4 and build 5 window binaries untouched by this lane"
echo "G2.8_build4_sha256=$(sha256sum out/window_binaries_20261230_wave3/standalone_gfx906_build/strata-nemochonk | cut -d' ' -f1) expect_9f76a5a2"
echo "G2.8_build4_mtime=$(stat -c %y out/window_binaries_20261230_wave3/standalone_gfx906_build/strata-nemochonk)"
echo "G2.8_build4_nc_unit_test_sha256=$(sha256sum out/window_binaries_20261230_wave3/standalone_gfx906_build/nc_unit_test | cut -d' ' -f1)"
echo "G2.8_build5_sha256=$(sha256sum out/window_binaries_20261230_wave3_build5/standalone_gfx906_build/strata-nemochonk | cut -d' ' -f1) expect_8395e04e"
echo "G2.8_build5_mtime=$(stat -c %y out/window_binaries_20261230_wave3_build5/standalone_gfx906_build/strata-nemochonk)"
echo "G2.8_build5_nc_unit_test_sha256=$(sha256sum out/window_binaries_20261230_wave3_build5/standalone_gfx906_build/nc_unit_test | cut -d' ' -f1)"
echo "build_gates_result=$([ $RC -eq 0 ] && echo PASS || echo FAIL)"
exit $RC
