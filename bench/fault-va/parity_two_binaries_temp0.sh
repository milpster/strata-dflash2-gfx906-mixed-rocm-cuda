#!/usr/bin/env bash
# Temp-0 output parity between two engine binaries on the same pack and tokens.
# One-shot generate, no server, no port. Requires the GPU to itself, so prod must be stopped first.
#   usage: parity_two_binaries_temp0.sh --a BIN_A --b BIN_B --pack DIR --tokens-file PATH [--max-new N] [--gpu LIST] [--out DIR]
set -euo pipefail
A=""; B=""; PACK=""; TF=""; MAXNEW=64; GPU="0,1"; OUT=""; ARGS=()
while [ $# -gt 0 ]; do case "$1" in
  --a) A=$2; shift 2;; --b) B=$2; shift 2;; --pack) PACK=$2; shift 2;;
  --tokens-file) TF=$2; shift 2;; --max-new) MAXNEW=$2; shift 2;;
  --gpu) GPU=$2; shift 2;; --out) OUT=$2; shift 2;;
  --native) ARGS+=(--native "$2"); shift 2;;
  --native-dense-gguf) ARGS+=(--native-dense-gguf "$2"); shift 2;;
  --ple-gguf) ARGS+=(--ple-gguf "$2"); shift 2;;
  --spec) ARGS+=(--spec "$2"); shift 2;;
  --prefill) ARGS+=(--prefill "$2"); shift 2;;
  --expert-profile) ARGS+=(--expert-profile "$2"); shift 2;;
  --expert-cache) ARGS+=(--expert-cache "$2"); shift 2;;
  *) echo "unknown arg: $1" >&2; exit 2;;
esac; done
OUT=${OUT:-/mnt/srcds/Strata/bench/fault-va/out/parity-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT"
fail() {  # $1 exit code, $2 reason; recorded in OUT so a guard exit is never silent
  echo "FATAL: $2" | tee "$OUT/refused.txt" >&2
  exit "$1"
}
[ -x "$A" ] && [ -x "$B" ] || fail 2 "both binaries must exist and be executable"
[ -f "$TF" ] || fail 2 "tokens file missing: $TF"
[ -d "$PACK" ] || fail 2 "pack missing: $PACK"

# refuse to run while prod serves: the point is an exclusive GPU
if curl -s -o /dev/null --max-time 3 http://127.0.0.1:8009/health; then
  fail 3 ":8009 answers; stop prod deliberately before a parity run (swift-1.5 needs it back afterwards)"
fi

export LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib
export HSA_OVERRIDE_GFX_VERSION=9.0.6

run() {  # $1 tag, $2 binary
  echo "[$1] $2"
  "$2" --pack "$PACK" "${ARGS[@]}" --tokens-file "$TF" --max-new "$MAXNEW" --temperature 0 --seed 1 \
        --gpu "$GPU" --dump-logits "$OUT/$1-logits.txt" > "$OUT/$1-out.txt" 2> "$OUT/$1-err.txt"
  echo "[$1] exit=$? bytes=$(stat -c %s "$OUT/$1-out.txt")"
}

run a "$A"
run b "$B"

# The comparable result is the generated token ids ("output" line). stdout also carries timings, so
# hashing whole stdout compares milliseconds, not the model. The logits dump is informational only: a
# native (IQ) pack never reaches the per-token dump site (generate.cpp:10713-10714), so empty is expected.
OA=$(grep -m1 '^output' "$OUT/a-out.txt" | sha256sum | cut -d' ' -f1)
OB=$(grep -m1 '^output' "$OUT/b-out.txt" | sha256sum | cut -d' ' -f1)
NA=$(grep -m1 '^output' "$OUT/a-out.txt" | wc -w)
NB=$(grep -m1 '^output' "$OUT/b-out.txt" | wc -w)
LA=$(stat -c %s "$OUT/a-logits.txt" 2>/dev/null || echo 0)
LB=$(stat -c %s "$OUT/b-logits.txt" 2>/dev/null || echo 0)
{ echo "a_output $OA"; echo "b_output $OB"; echo "a_output_words $NA"; echo "b_output_words $NB";
  echo "a_logits_bytes $LA"; echo "b_logits_bytes $LB"; } > "$OUT/parity.txt"
if [ "$LA" -gt 0 ] && [ "$LB" -gt 0 ]; then echo "logits compared (both dumps non-empty)" >> "$OUT/parity.txt"; else echo "logits NOT compared: a native pack writes no rows (expected)" >> "$OUT/parity.txt"; fi
if [ "$OA" = "$OB" ] && [ "$NA" = "$NB" ] && [ "$NA" -gt 1 ]; then
  echo "PARITY PASS: identical generated tokens ($OA), $NA words" | tee -a "$OUT/parity.txt"; exit 0
fi
echo "PARITY FAIL: output $OA vs $OB ($NA vs $NB words)" | tee -a "$OUT/parity.txt"
echo "first differing output line:"
diff "$OUT/a-out.txt" "$OUT/b-out.txt" | head -20 || true
exit 1