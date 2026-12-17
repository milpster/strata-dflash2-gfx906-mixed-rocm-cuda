#!/bin/bash
# selftest for E_summarize_capture.py on synthetic fixtures (no GPU, no nsys run).
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=$(cd "$here/.." && pwd)
out=$here/out
rm -rf "$out"; mkdir -p "$out"
fail=0

python3 "$dir/E_summarize_capture.py" --engine-log "$here/fixture.engine.log.txt" \
  --layer-split 30 > "$out/engine.txt" 2>&1 || fail=1
grep -q '^records: 5 (valid=1: 4, valid=0: 1, rc!=0: 1)$' "$out/engine.txt" || { echo "FAIL records"; cat "$out/engine.txt"; fail=1; }
grep -q '^stage (layer_split=30): stage0=3 stage1=2 unknown=0$' "$out/engine.txt" || { echo "FAIL stage"; fail=1; }
grep -q '^threads: 111=3 222=2$' "$out/engine.txt" || { echo "FAIL threads"; fail=1; }
grep -q '^take ms (valid): n=4 min=0.000 p50=0.800 p90=2.500 max=2.500$' "$out/engine.txt" || { echo "FAIL take"; fail=1; }
grep -q '^finish ms (valid): n=4 min=0.400 p50=1.100 p90=3.000 max=3.000$' "$out/engine.txt" || { echo "FAIL finish"; fail=1; }
grep -q '^frames: total=4 zero=2 parked=1 valid0=1$' "$out/engine.txt" || { echo "FAIL frames"; fail=1; }
grep -q '^rc: rc-5=1$' "$out/engine.txt" || { echo "FAIL rc"; fail=1; }
grep -q '^cap lines: 1 (dev CUDA0 cap 65536 thr 111 at 1500 ms)$' "$out/engine.txt" || { echo "FAIL cap"; fail=1; }
grep -q '^decode windows: 3$' "$out/engine.txt" || { echo "FAIL decode"; fail=1; }
grep -q '^helper: reqs=11745 rows=89730 bytes=918835200 timeouts=0 fallbacks=0$' "$out/engine.txt" || { echo "FAIL helper"; fail=1; }

# CUDA-1: the engine prints a negative device token; one record must parse with device -1.
printf '%s\n' 'strata helper-wait: dev CUDA-1 layer 0 htok 3 rows 18 take 8.169 ms finish 8.191 ms frames 1 parked 0 valid 1 rc 0 at 3947611 ms thr 7268009750769196029' \
  > "$out/cuda_negative.engine.log.txt"
python3 "$dir/E_summarize_capture.py" --engine-log "$out/cuda_negative.engine.log.txt" \
  --layer-split 30 > "$out/cuda_negative.txt" 2>&1 || fail=1
grep -q '^records: 1 (valid=1: 1, valid=0: 0, rc!=0: 0)$' "$out/cuda_negative.txt" \
  || { echo "FAIL cuda-negative records"; cat "$out/cuda_negative.txt"; fail=1; }
grep -q '^stage (layer_split=30): stage0=1 stage1=0 unknown=0$' "$out/cuda_negative.txt" \
  || { echo "FAIL cuda-negative stage"; fail=1; }
grep -q '^threads: 7268009750769196029=1$' "$out/cuda_negative.txt" \
  || { echo "FAIL cuda-negative thread"; fail=1; }
python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import E_summarize_capture as E; m = E.REC.match(open(sys.argv[2], encoding="utf-8").read().strip()); sys.exit(0 if m and int(m.group(1)) == -1 else 1)' \
  "$dir" "$out/cuda_negative.engine.log.txt" \
  || { echo "FAIL cuda-negative device"; fail=1; }

python3 "$dir/E_summarize_capture.py" --nsys-sqlite "$here/fixture.nsys.sqlite" \
  > "$out/nsys.txt" 2>&1 || fail=1
grep -q '^schema: 3.24.0$' "$out/nsys.txt" || { echo "FAIL schema"; cat "$out/nsys.txt"; fail=1; }
grep -q '^kernel spans: 4 total 1.450 ms$' "$out/nsys.txt" || { echo "FAIL kernel total"; fail=1; }
grep -q '^api spans: 4 total 0.025 ms$' "$out/nsys.txt" || { echo "FAIL api total"; fail=1; }
grep -q 'q8_1_expert_gemm' "$out/nsys.txt" || { echo "FAIL kernel name"; fail=1; }
grep -q 'cudaLaunchKernel' "$out/nsys.txt" || { echo "FAIL api name"; fail=1; }

# offset mode: skipping the whole file yields no records (exit 4)
size=$(stat -c %s "$here/fixture.engine.log.txt")
python3 "$dir/E_summarize_capture.py" --engine-log "$here/fixture.engine.log.txt" \
  --engine-offset "$size" > "$out/offset.txt" 2>&1
[ $? -eq 4 ] || { echo "FAIL offset exit"; fail=1; }
grep -q 'records: 0' "$out/offset.txt" || { echo "FAIL offset text"; fail=1; }

# clock pair present (default <sqlite dir>/clock-pair.txt): offset and latency, rc 0
python3 "$dir/E_summarize_capture.py" --nsys-sqlite "$here/fixture.nsys.sqlite" \
  > "$out/clock_present.txt" 2>&1
[ $? -eq 0 ] || { echo "FAIL clock pair present exit"; fail=1; }
grep -q '^clock offset (capture base - wall at nsys start): 2000.000 ms$' "$out/clock_present.txt" \
  || { echo "FAIL clock offset"; fail=1; }
grep -q '^decode-start marker -> first captured span: 2000.900 ms$' "$out/clock_present.txt" \
  || { echo "FAIL clock latency"; fail=1; }
grep -q '^nsys start window: 5.000 ms (wall_before -> wall_after); mono residual 0.050 ms$' \
  "$out/clock_present.txt" || { echo "FAIL clock window"; fail=1; }

# clock pair absent: one line, still exit 0, no offset/latency lines
python3 "$dir/E_summarize_capture.py" --nsys-sqlite "$here/fixture.nsys.sqlite" \
  --clock-pair "$out/missing-clock-pair.txt" > "$out/clock_absent.txt" 2>&1
[ $? -eq 0 ] || { echo "FAIL clock pair absent exit"; fail=1; }
grep -q '^clock-pair: missing ' "$out/clock_absent.txt" || { echo "FAIL clock pair absent line"; fail=1; }
grep -q 'clock offset (capture base' "$out/clock_absent.txt" && { echo "FAIL clock offset on absent pair"; fail=1; }

# zero captured kernel spans: exit 4, one stderr line, one line with both counts, no table block
python3 "$dir/E_summarize_capture.py" --engine-log "$here/fixture.engine.log.txt" \
  --nsys-sqlite "$here/fixture.zero-kernel.sqlite" \
  > "$out/zero.txt" 2> "$out/zero.err"
[ $? -eq 4 ] || { echo "FAIL zero-span exit"; fail=1; }
[ "$(wc -l < "$out/zero.err")" -eq 1 ] || { echo "FAIL zero-span stderr"; fail=1; }
grep -q '^capture: engine helper reqs=11745 captured kernel spans=0$' "$out/zero.txt" \
  || { echo "FAIL zero-span counts"; fail=1; }
grep -q '== nsys sqlite ==' "$out/zero.txt" && { echo "FAIL zero-span table leaked"; fail=1; }
grep -q '^records: 5 ' "$out/zero.txt" || { echo "FAIL zero-span engine summary"; fail=1; }

# missing data must fail, not print a happy summary
python3 "$dir/E_summarize_capture.py" --nsys-sqlite "$here/fixture.engine.log.txt" \
  > "$out/bad.txt" 2>&1
[ $? -ne 0 ] || { echo "FAIL bad sqlite accepted"; fail=1; }

# missing, empty and corrupt exports: distinct non-zero, one stderr line, no nsys block
: > "$out/empty.sqlite"
printf 'not a database\n' > "$out/garbage.sqlite"
python3 "$dir/E_summarize_capture.py" --nsys-sqlite "$out/missing.sqlite" \
  > "$out/missing.txt" 2> "$out/missing.err"
[ $? -eq 3 ] || { echo "FAIL missing sqlite exit"; fail=1; }
[ ! -s "$out/missing.txt" ] || { echo "FAIL missing sqlite stdout"; fail=1; }
[ "$(wc -l < "$out/missing.err")" -eq 1 ] || { echo "FAIL missing sqlite stderr"; fail=1; }
python3 "$dir/E_summarize_capture.py" --nsys-sqlite "$out/empty.sqlite" \
  > "$out/empty.txt" 2> "$out/empty.err"
[ $? -eq 4 ] || { echo "FAIL empty sqlite exit"; fail=1; }
[ ! -s "$out/empty.txt" ] || { echo "FAIL empty sqlite stdout"; fail=1; }
[ "$(wc -l < "$out/empty.err")" -eq 1 ] || { echo "FAIL empty sqlite stderr"; fail=1; }
python3 "$dir/E_summarize_capture.py" --nsys-sqlite "$out/garbage.sqlite" \
  > "$out/garbage.txt" 2> "$out/garbage.err"
[ $? -eq 3 ] || { echo "FAIL garbage sqlite exit"; fail=1; }
[ ! -s "$out/garbage.txt" ] || { echo "FAIL garbage sqlite stdout"; fail=1; }
[ "$(wc -l < "$out/garbage.err")" -eq 1 ] || { echo "FAIL garbage sqlite stderr"; fail=1; }
# engine records survive a failed capture, but no nsys block is invented
python3 "$dir/E_summarize_capture.py" --engine-log "$here/fixture.engine.log.txt" \
  --nsys-sqlite "$out/missing.sqlite" > "$out/engine_only.txt" 2> "$out/engine_only.err"
[ $? -eq 3 ] || { echo "FAIL engine+missing exit"; fail=1; }
grep -q '^records: 5 ' "$out/engine_only.txt" || { echo "FAIL engine+missing records"; fail=1; }
grep -q '== nsys sqlite ==' "$out/engine_only.txt" && { echo "FAIL nsys block leaked"; fail=1; }

if [ "$fail" -eq 0 ]; then echo "selftest ok"; else echo "selftest FAILED"; fi
exit "$fail"