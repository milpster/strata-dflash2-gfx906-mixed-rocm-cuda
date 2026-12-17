#!/usr/bin/env bash
set -u
ROOT=/mnt/srcds/Strata
L=$ROOT/run/qq-strict-20261217/legacy
Q=$ROOT/bench/ab-v0210/quality/out
mkdir -p "$L"
cd "$ROOT" || exit 1
git show HEAD:tools/quant_quality.py > "$L/qq_head.py"
git show HEAD:tools/quant_quality_gate_check.py > "$L/gate_head.py"
sha256sum "$L/qq_head.py" "$L/gate_head.py"
out=$L/legacy_identity.log
: > "$out"
for arm in qq0218-F qq0218-N0 qq0218-N1; do
  python3 "$L/qq_head.py" compare "$Q/qq0218-F.tsv" "$Q/$arm.tsv" > "$L/head_$arm.txt" 2>&1; a=$?
  python3 "$ROOT/tools/quant_quality.py" compare "$Q/qq0218-F.tsv" "$Q/$arm.tsv" > "$L/new_$arm.txt" 2>&1; b=$?
  if cmp -s "$L/head_$arm.txt" "$L/new_$arm.txt" && [ "$a" = "$b" ]; then
    echo "compare $arm identical rc=$a" >> "$out"
  else
    echo "compare $arm DIFFERS rc=$a/$b" >> "$out"
  fi
  python3 "$L/gate_head.py" < "$L/head_$arm.txt" > "$L/head_${arm}_gate.txt" 2>&1; c=$?
  python3 "$ROOT/tools/quant_quality_gate_check.py" < "$L/head_$arm.txt" > "$L/new_${arm}_gate.txt" 2>&1; d=$?
  if cmp -s "$L/head_${arm}_gate.txt" "$L/new_${arm}_gate.txt" && [ "$c" = "$d" ]; then
    echo "gate $arm identical rc=$c" >> "$out"
  else
    echo "gate $arm DIFFERS rc=$c/$d" >> "$out"
  fi
done
printf 'reference: /q/ref.tsv\nrun.tsv all 100 100.00%% 0.00000 0.0000 1.000 1.000\n' > "$L/syn_pass.txt"
printf 'reference: /q/ref.tsv\nrun.tsv all 100 98.90%% 0.0200 1.0500 1.010 1.000\n' > "$L/syn_fail.txt"
printf 'garbage\n' > "$L/syn_garbage.txt"
printf 'reference: /q/run.tsv\nrun.tsv all 100 100.00%% 0.00000 0.0000 1.000 1.000\n' > "$L/syn_self.txt"
for t in syn_pass syn_fail syn_garbage syn_self; do
  python3 "$L/gate_head.py" < "$L/$t.txt" > "$L/${t}_head_gate.txt" 2>&1; e=$?
  python3 "$ROOT/tools/quant_quality_gate_check.py" < "$L/$t.txt" > "$L/${t}_new_gate.txt" 2>&1; f=$?
  if cmp -s "$L/${t}_head_gate.txt" "$L/${t}_new_gate.txt" && [ "$e" = "$f" ]; then
    echo "gate $t identical rc=$e" >> "$out"
  else
    echo "gate $t DIFFERS rc=$e/$f" >> "$out"
  fi
done
cat "$out"
