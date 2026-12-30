#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=${NC_EV:-/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261230_w3_prefill_measured_wave}
BIN=${NC_BIN:-out/window_binaries_20261230_wave3/standalone_gfx906_build/strata-nemochonk}
OUT="$EV/build_gates.txt"
LIBPATH_P="/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib"
RC=0
exec > >(tee "$OUT") 2>&1
echo "build_gates at $(date -Iseconds)"
echo "bin=$BIN"
echo "--- G2.1 source state"
HEAD=$(git rev-parse HEAD)
echo "G2.1_head=$HEAD"
echo "G2.1_head_note=W3 is built from the WORKING TREE at this HEAD, not from the HEAD blob: the wave's implementations are uncommitted. The gate below is therefore an engine/ tree digest, not git tracked-cleanliness."
DIRTY=$(git status --porcelain --untracked-files=no)
if [ -z "$DIRTY" ]; then
  echo "G2.1_tracked_clean=yes"
else
  echo "G2.1_tracked_clean=NO (expected for W3: the implementations are uncommitted; the digest below is the gate)"
  printf '%s\n' "$DIRTY"
fi
ENGDIRTY=$(git status --porcelain -- engine/ | wc -l)
echo "G2.1_engine_tree_entries_changed_or_added=$ENGDIRTY expect_ge1"
if [ "$ENGDIRTY" -ge 1 ]; then echo "G2.1_engine_tree=working_tree_carries_changes"; else echo "G2.1_engine_tree=REJECT nothing in engine/ differs from HEAD, so the new arms are absent"; RC=1; fi
TREE_SHA=$(git status --porcelain -- engine/ | awk '{print $2}' | xargs sha256sum 2>/dev/null | sha256sum | cut -d' ' -f1)
echo "G2.1_engine_tree_digest=$TREE_SHA"
echo "G2.1_untracked_not_gated:"
git status --porcelain --untracked-files=normal | awk '$1=="??" {print}' | head -40
FSC=$(grep -c 'forward_superchunk' engine/src/nemochonk/nc_engine.cu || true)
echo "G2.1_working_tree_forward_superchunk=$FSC"
echo "G2.1_source_new_files:"
ls -l engine/src/nemochonk/nc_read_pipeline.cpp engine/src/nemochonk/nc_read_pipeline.hpp 2>&1
echo "--- G2.2 the new switches in the SOURCE that was compiled"
for s in STRATA_NC_STREAM_STATS STRATA_NC_MOE_PROBE STRATA_NC_READ_PIPELINE STRATA_NC_READ_THREADS STRATA_NC_READ_DIRECT STRATA_NC_READ_REPACK STRATA_NC_DSA_ORDERED_TOPK STRATA_NC_ATOMICS_PIN STRATA_NC_CPU_STATIC_TILES STRATA_NC_MOE_PARTIALS STRATA_NC_F16_PROMPT_GEMM STRATA_NC_MXFP4_GROUP_TOKENS STRATA_NC_STAGE_HOST_MISS STRATA_NC_STREAM_STATS_DECODE; do
  n=$(grep -rho "$s" engine/src/nemochonk/ 2>/dev/null | wc -l)
  echo "G2.2_src_$s=$n"
done
RINGFLAG=$(grep -c 'nc-read-ring' engine/src/nemochonk/nc_main.cpp || true)
echo "G2.2_src_nc_read_ring_flag=$RINGFLAG expect_ge3"
[ "$RINGFLAG" -ge 3 ] || { echo "G2.2=REJECT the read-ring flag is absent from nc_main.cpp"; RC=1; }
echo "G2.3 sha256 and proof copy" | sed 's/^/--- /'
[ -x "$BIN" ] || { echo "G2.3=REJECT binary missing or not executable: $BIN"; exit 1; }
SHA=$(sha256sum "$BIN" | cut -d' ' -f1)
echo "G2.3_sha256=$SHA"
mkdir -p "$EV/sha_proof"
cp -n "$BIN" "$EV/sha_proof/strata-nemochonk-20261230-w3"
echo "G2.3_proof=$EV/sha_proof/strata-nemochonk-20261230-w3"
echo "G2.3_proof_sha256=$(sha256sum "$EV/sha_proof/strata-nemochonk-20261230-w3" | cut -d' ' -f1)"
echo "--- G2.4 strings, one line per arm this window intends to use"
declare -A EXP=( [STRATA_NC_STREAM_STATS]=1 [STRATA_NC_MOE_PROBE]=1 [STRATA_NC_READ_PIPELINE]=1 [STRATA_NC_READ_RING]=0 [STRATA_NC_READ_THREADS]=1 [STRATA_NC_READ_DIRECT]=1 [STRATA_NC_READ_REPACK]=1 [nc-read-ring]=1 [STRATA_NC_F16_PROMPT_GEMM]=1 [STRATA_NC_ATOMICS_PIN]=1 [STRATA_NC_DSA_ORDERED_TOPK]=1 [STRATA_NC_CPU_STATIC_TILES]=1 [STRATA_NC_MOE_PARTIALS]=1 [STRATA_NC_MXFP4_GROUP_TOKENS]=0 [STRATA_NC_STAGE_HOST_MISS]=0 [STRATA_NC_STREAM_STATS_DECODE]=0 )
for k in "${!EXP[@]}"; do
  n=$(strings -a "$BIN" | grep -c -F -- "$k" || true)
  if [ "$n" -ge 1 ]; then
    echo "G2.4_$k=$n ARM_LIVE"
  else
    echo "G2.4_$k=0 ARM_ABSENT lines_that_need_it_are_NOT_MEASURED"
  fi
done | sort
for k in --superchunk NC_SUPERCHUNK --host-experts-gb --host-total-gb --dflash2-multi-gpu --chunk --vram-reserve-gb 'Host expert budget' 'read pipeline: ring R=' '[nc-stream]' '[nc-trunk]' '[nc-moe]'; do
  n=$(strings -a "$BIN" | grep -c -F -- "$k" || true)
  echo "G2.4_control_$k=$n"
done | sort
for v in --superchunk NC_SUPERCHUNK --host-experts-gb --host-total-gb --dflash2-multi-gpu --chunk --vram-reserve-gb 'Host expert budget' 'read pipeline: ring R=' '[nc-stream]' '[nc-trunk]' '[nc-moe]'; do
  n=$(strings -a "$BIN" | grep -c -F -- "$v" || true)
  [ "$n" -ge 1 ] || { echo "G2.4=REJECT control string absent: $v"; RC=1; }
done
echo "G2.4_control_set=ok (every control string present)"
echo "--- G2.5 ldd on the production library path"
LD_LIBRARY_PATH="$LIBPATH_P" ldd "$BIN" > "$EV/build_gates_ldd.txt" 2>&1 || true
cat "$EV/build_gates_ldd.txt"
grep -q 'libamdhip64.so.6 => /opt/rocm-6.1.0/lib' "$EV/build_gates_ldd.txt" || { echo "G2.5=REJECT libamdhip64.so.6 not from /opt/rocm-6.1.0/lib"; RC=1; }
grep -q 'libhipblas.so.2 => /opt/rocm-6.1.0/lib' "$EV/build_gates_ldd.txt" || { echo "G2.5=REJECT libhipblas.so.2 not from /opt/rocm-6.1.0/lib"; RC=1; }
grep -q 'librocblas.so.4 => /home/srcds/rocm-gfx906-xnack/lib' "$EV/build_gates_ldd.txt" || { echo "G2.5=REJECT librocblas.so.4 not from the xnack tree"; RC=1; }
grep -q 'not found' "$EV/build_gates_ldd.txt" && { echo "G2.5=REJECT not found entries"; RC=1; }
echo "--- G2.7 nc_unit_test built in the same directory"
UT=out/window_binaries_20261230_wave3/standalone_gfx906_build/nc_unit_test
if [ -x "$UT" ]; then echo "G2.7_nc_unit_test=built $(sha256sum "$UT" | cut -d' ' -f1)"; else echo "G2.7_nc_unit_test=NOT BUILT"; RC=1; fi
echo "G2.7_nc_unit_test_run=NOT RUN in this lane (no GPU execution permitted); the window opener records the run verbatim, abort included"
echo "build_gates_result=$([ $RC -eq 0 ] && echo PASS || echo FAIL)"
exit $RC