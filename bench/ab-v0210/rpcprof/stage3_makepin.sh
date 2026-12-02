#!/usr/bin/env bash
# stage3_makepin.sh - make the STAGE 3 trial pin from a build directory.  Nothing is booted, nothing is
# sent to a port, no process is touched: a pin is files on disk plus the manifest a later window reads to
# prove WHAT it is about to boot before it fires a leg (the box rule: verify a trial's identity from its
# boot lines - this writes the lines those boot lines are compared against).
#
# The pin is the winner-pin-38g precedent: frozen binary copies + SHA256SUMS + a README that names the
# identity.  Engine from the build; the helper copied from the LIVE prod binary, because every stage-3
# lever is engine-side env (Q8_K: src/core/expert_helper_socket.cpp:681, PIPE: src/prefill/prefill.cpp:3630)
# and this stage changes no helper code - so its identity is recorded, not rebuilt.
#
# Identity is judged by the RUNTIME-ENV ldd, never a bare ldd: after the reboot this box's ldconfig lists
# /opt/rocm-6.4.4 first for every binary, which is a false alarm.  Expected under LD_LIBRARY_PATH=
# /home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib - libhipblas.so.2 and libamdhip64.so.6 from
# /opt/rocm-6.1.0/lib, librocblas.so.4 from /home/srcds/rocm-gfx906-xnack/lib, zero "not found".
#
# The pin is a trial artifact: it is never promoted and never replaces a prod pin; promotion is the
# operator's word alone.
#
# Quoting rule for this file: NEVER a backtick, and no double-quoted text that could read as a command.
# This script copies executables, so a stray command substitution would RUN the binary it is pinning (it
# happened once: a ``strata-engine`` in a README echo started the engine on its usage path).  Single quotes
# around names, $(...) only where expansion is wanted.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$REPO/../../.." && pwd)"          # bench/ab-v0210/rpcprof -> the tree root
BUILD="$REPO/build-906-stage3"
PIN="$REPO/run/stage3-pin"
HELPER="/mnt/srcds/Strata/v0211/build-mixed-gpu/rpcw-cuda/strata-expert-helper-patient"
RT_LD="LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build)  BUILD="$2";  shift 2 ;;
    --pin)    PIN="$2";    shift 2 ;;
    --helper) HELPER="$2"; shift 2 ;;
    *) echo "stage3_makepin: unknown argument $1" >&2; exit 2 ;;
  esac
done

ENGINE="$BUILD/strata"
[[ -x "$ENGINE" ]] || { echo "stage3_makepin: no engine at $ENGINE (build first)" >&2; exit 1; }
[[ -x "$HELPER" ]] || { echo "stage3_makepin: no helper at $HELPER" >&2; exit 1; }
mkdir -p "$PIN"
cp -f "$ENGINE" "$PIN/strata-engine"
cp -f "$HELPER" "$PIN/strata-expert-helper-patient"
chmod 755 "$PIN/strata-engine" "$PIN/strata-expert-helper-patient"

sha_of() { sha256sum "$1" | cut -d' ' -f1; }
ESHA=$(sha_of "$PIN/strata-engine")
HSHA=$(sha_of "$PIN/strata-expert-helper-patient")

# the build's own options, read from its cache - what the leg's boot lines are checked against
# The cache writes NAME:TYPE=value; the name comes in as $1 (no -D prefix).  A name that reads back
# empty is reported MISSING rather than blank, so the manifest never looks authoritative while saying nothing.
cache_opt() { local v; v=$(sed -n "s/^$1:[A-Z]*=//p" "$BUILD/CMakeCache.txt" | head -1); printf '%s\n' "${v:-MISSING}"; }
GFX=$(cache_opt STRATA_HIP_GFX906); ARCH=$(cache_opt CMAKE_HIP_ARCHITECTURES)
HCC=$(cache_opt CMAKE_HIP_COMPILER); PREFIX=$(cache_opt CMAKE_PREFIX_PATH)
DF2=$(cache_opt STRATA_ENABLE_DFLASH2); DF2H=$(cache_opt STRATA_HAVE_DFLASH2)

# the runtime-env ldd identity (the arbiter on this box), captured for the README
LDD_OUT=$(env $RT_LD ldd "$PIN/strata-engine" | grep -E 'libhipblas|libamdhip64|librocblas' | sed 's/^[[:space:]]*//' || true)
LDD_MISSING=$(env $RT_LD ldd "$PIN/strata-engine" | grep -c 'not found' || true)

PIN_ENV=$(python3 -c "import json,sys; sys.path.insert(0,'$REPO/bench/ab-v0210/rpcprof'); import ab9_mkarms3 as m; print(json.dumps(m.PIN_DEFAULT_ENV, sort_keys=True))")

{
  echo "# Stage 3 trial pin - PP retune (Q8_K + PIPE default-on, the DEEP_TOK grid)"
  echo
  echo "Frozen copies of the binaries a stage-3 trial boots, plus the identity a window verifies BEFORE it"
  echo "fires a leg.  Trial artifact: never promoted, never replaces a prod pin - promotion is the operator's"
  echo "word alone.  Made by bench/ab-v0210/rpcprof/stage3_makepin.sh; regenerate by its own command line."
  echo
  echo "- engine: strata-engine = $BUILD/strata, sha256 $ESHA, sha16 ${ESHA:0:16}, $(stat -c %s "$PIN/strata-engine") B, mtime $(stat -c %y "$PIN/strata-engine")"
  echo "- helper: strata-expert-helper-patient = $HELPER (the LIVE prod helper: stage 3 changes no helper code), sha256 $HSHA, $(stat -c %s "$PIN/strata-expert-helper-patient") B"
  echo "- source: $(git -C "$REPO" rev-parse --abbrev-ref HEAD) @ $(git -C "$REPO" rev-parse --short HEAD)"
  echo "- build options: STRATA_HIP_GFX906=$GFX CMAKE_HIP_ARCHITECTURES=$ARCH CMAKE_HIP_COMPILER=$HCC"
  echo "  CMAKE_PREFIX_PATH=$PREFIX STRATA_ENABLE_DFLASH2=$DF2 STRATA_HAVE_DFLASH2=$DF2H"
  echo "- runtime-env ldd (the arbiter here; a bare ldd shows /opt/rocm-6.4.4 after the reboot and is a false alarm):"
  echo '  ```'
  echo "$LDD_OUT"
  echo "  not-found count: $LDD_MISSING"
  echo '  ```'
  echo "- pin default env (what the pin boots with; the engine's compiled defaults stay OFF): $PIN_ENV"
  echo "- arms: bench/ab-v0210/rpcprof/ab9_mkarms3.py writes them from the LIVE prod config; the boot config for"
  echo "  this pin is: ab9_mkarms3.py --runtime pin --out <cfg> --elog <log> (or --runtime s0..s6 for a named row)."
  echo "- per-arm boot expectation (the check that catches a presence-only key contamination at boot):"
  echo "  The serve line reports prompt_last_image_format (src/prefill/prefill.cpp:6906); image_format 2 is the"
  echo "  Q8_K wire, live.  An arm whose env carries Q8_K=1 must show 2, or the helper's typed refusal with the"
  echo "  same-layer CPU fallback - a refusal is a RESULT to report, never a pass.  An arm that omits the key"
  echo "  must NEVER show 2: the gate is presence-only, so a written \"0\" would show up here as 2 anyway."
  python3 - "$REPO" <<'PYEOF'
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(sys.argv[1]) / "bench/ab-v0210/rpcprof"))
import ab9_mkarms3 as m
for arm in ("s0", "s1", "s2", "s3", "s4", "s5", "s6"):
    env = m.LEVERS[arm]["env"]
    q = env.get("STRATA_EXPERT_HELPER_Q8K")
    tier = env.get("STRATA_PREFILL_HELPER", "-")
    pipe = env.get("STRATA_PREFILL_HELPER_PIPE", "absent")
    deep = env.get("STRATA_PREFILL_HELPER_DEEP_TOK", "2048 (compiled default)")
    want = ("image_format 2 expected (or helper refusal + CPU fallback: a result, not a pass)"
            if q == "1" else "image_format must NOT be 2 (Q8_K key absent from this arm)")
    if tier == "0":
        want = "no prompt-tier claim lines at all (tier off)"
    print(f"    {arm}: tier={tier} PIPE={pipe} Q8K={(q or 'ABSENT')} DEEP_TOK={deep} -> {want}")
PYEOF
} > "$PIN/README.md"

( cd "$REPO" && sha256sum "run/$(basename "$PIN")/strata-engine" "run/$(basename "$PIN")/strata-expert-helper-patient" ) > "$PIN/SHA256SUMS"

echo "stage3_makepin: pin=$PIN"
echo "  engine sha16=${ESHA:0:16} helper sha16=${HSHA:0:16} ldd_not_found=$LDD_MISSING"
echo "  pin default env: $PIN_ENV"
