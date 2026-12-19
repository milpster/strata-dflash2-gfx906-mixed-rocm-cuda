#!/usr/bin/env bash
# stage4_makepin.sh - make the STAGE 4 trial pin from a build directory.  Nothing is booted, nothing is
# sent to a port, no process is touched: a pin is files on disk plus the manifest a later window reads to
# prove WHAT it is about to boot before it fires a leg (the box rule: verify a trial's identity from its
# boot lines - this writes the lines those boot lines are compared against).
#
# The pin is the winner-pin-38g / stage3-pin precedent: frozen binary copies + SHA256SUMS + a README that
# names the identity, PLUS the rpcw-hip / rpcw-cuda layout the diagnostic harness boots (diag_boot.sh
# asserts <pin>/rpcw-hip/strata against WANT_SHA).  Engine from the build; the helper copied from the LIVE
# prod binary, because the stage-4 changes are engine-side client slots (expert_helper_socket is the
# engine's client; no helper-server code changed) - so its identity is recorded, not rebuilt, and the
# window's boot-time identity check re-proves it.
#
# Identity is judged by the RUNTIME-ENV ldd, never a bare ldd: after the reboot this box's ldconfig lists
# /opt/rocm-6.4.4 first for every binary, which is a false alarm.  Expected under LD_LIBRARY_PATH=
# /home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib - libhipblas.so.2 and libamdhip64.so.6 from
# /opt/rocm-6.1.0/lib, librocblas.so.4 from /home/srcds/rocm-gfx906-xnack/lib, zero 'not found'.
#
# The pin is a trial artifact: it is never promoted and never replaces a prod pin; promotion is the
# operator's word alone.
#
# Quoting rule for this file: NEVER a backtick, and no double-quoted text that could read as a command.
# This script copies executables, so a stray command substitution would RUN the binary it is pinning (it
# happened once: a 'strata-engine' in a README echo started the engine on its usage path).  Single quotes
# around names, $(...) only where expansion is wanted.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$REPO/../../.." && pwd)"          # bench/ab-v0210/rpcprof -> the tree root
BUILD="$REPO/build-906"
PIN="$REPO/run/stage4-pin"
HELPER="/mnt/srcds/Strata/v0211/build-mixed-gpu/rpcw-cuda/strata-expert-helper-patient"
RT_LD="LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build)  BUILD="$2";  shift 2 ;;
    --pin)    PIN="$2";    shift 2 ;;
    --helper) HELPER="$2"; shift 2 ;;
    *) echo "stage4_makepin: unknown argument $1" >&2; exit 2 ;;
  esac
done

ENGINE="$BUILD/strata"
[[ -x "$ENGINE" ]] || { echo "stage4_makepin: no engine at $ENGINE (build first)" >&2; exit 1; }
[[ -x "$HELPER" ]] || { echo "stage4_makepin: no helper at $HELPER" >&2; exit 1; }
mkdir -p "$PIN/rpcw-hip" "$PIN/rpcw-cuda"
cp -f "$ENGINE" "$PIN/strata-engine"
cp -f "$ENGINE" "$PIN/rpcw-hip/strata"
cp -f "$HELPER" "$PIN/strata-expert-helper-patient"
cp -f "$HELPER" "$PIN/rpcw-cuda/strata-expert-helper"
chmod 755 "$PIN/strata-engine" "$PIN/strata-expert-helper-patient" "$PIN/rpcw-hip/strata" "$PIN/rpcw-cuda/strata-expert-helper"

sha_of() { sha256sum "$1" | cut -d' ' -f1; }
ESHA=$(sha_of "$PIN/strata-engine")
HSHA=$(sha_of "$PIN/strata-expert-helper-patient")
# the bootable copies must be bit-identical to the identity copies - the boot asserts the rpcw-hip sha
[[ "$(sha_of "$PIN/rpcw-hip/strata")" = "$ESHA" ]] || { echo "stage4_makepin: rpcw-hip/strata sha mismatch" >&2; exit 1; }
[[ "$(sha_of "$PIN/rpcw-cuda/strata-expert-helper")" = "$HSHA" ]] || { echo "stage4_makepin: rpcw-cuda helper sha mismatch" >&2; exit 1; }

# the build's own options, read from its cache - what the leg's boot lines are checked against
cache_opt() { local v; v=$(sed -n "s/^$1:[A-Z]*=//p" "$BUILD/CMakeCache.txt" | head -1); printf '%s\n' "${v:-MISSING}"; }
GFX=$(cache_opt STRATA_HIP_GFX906); ARCH=$(cache_opt CMAKE_HIP_ARCHITECTURES)
HCC=$(cache_opt CMAKE_HIP_COMPILER); PREFIX=$(cache_opt CMAKE_PREFIX_PATH)
DF2=$(cache_opt STRATA_ENABLE_DFLASH2); DF2H=$(cache_opt STRATA_HAVE_DFLASH2)

# the runtime-env ldd identity (the arbiter on this box), captured for the README
LDD_OUT=$(env $RT_LD ldd "$PIN/strata-engine" | grep -E 'libhipblas|libamdhip64|librocblas' | sed 's/^[[:space:]]*//' || true)
LDD_MISSING=$(env $RT_LD ldd "$PIN/strata-engine" | grep -c 'not found' || true)

{
  echo "# Stage 4 trial pin - the expert-helper x pipeline-windows coexistence"
  echo
  echo "Frozen copies of the binaries a stage-4 trial boots, plus the identity a window verifies BEFORE it"
  echo "fires a leg.  Trial artifact: never promoted, never replaces a prod pin - promotion is the operator's"
  echo "word alone.  Made by bench/ab-v0210/rpcprof/stage4_makepin.sh; regenerate by its own command line."
  echo
  echo "- engine: strata-engine = $BUILD/strata, sha256 $ESHA, sha16 ${ESHA:0:16}, $(stat -c %s "$PIN/strata-engine") B, mtime $(stat -c %y "$PIN/strata-engine")"
  echo "- helper: strata-expert-helper-patient = $HELPER (the LIVE prod helper: stage 4 changes engine-side"
  echo "  client code only - expert_helper_socket is the engine's client, no helper-server code changed),"
  echo "  sha256 $HSHA, $(stat -c %s "$PIN/strata-expert-helper-patient") B"
  echo "- source: $(git -C "$REPO" rev-parse --abbrev-ref HEAD) @ $(git -C "$REPO" rev-parse --short HEAD)"
  echo "- build options: STRATA_HIP_GFX906=$GFX CMAKE_HIP_ARCHITECTURES=$ARCH CMAKE_HIP_COMPILER=$HCC"
  echo "  CMAKE_PREFIX_PATH=$PREFIX STRATA_ENABLE_DFLASH2=$DF2 STRATA_HAVE_DFLASH2=$DF2H"
  echo "- runtime-env ldd (the arbiter here; a bare ldd shows /opt/rocm-6.4.4 after the reboot and is a false alarm):"
  echo '  ```'
  echo "$LDD_OUT"
  echo "  not-found count: $LDD_MISSING"
  echo '  ```'
  echo "- the layout the harness boots: rpcw-hip/strata (sha-identical to strata-engine, asserted here) and"
  echo "  rpcw-cuda/strata-expert-helper (sha-identical to the helper, asserted here); diag_boot.sh boots"
  echo "  <pin>/rpcw-hip/strata and asserts it against WANT_SHA = $ESHA"
  echo "- the stage-4 gate: the coexistence engages ONLY with BOTH the expert-helper socket AND"
  echo "  --pipeline-windows>=2 AND STRATA_HELPER_PIPELINE_WINDOWS=1 in the arm env.  With the env unset the"
  echo "  engine refuses the combination in the same words as the last release (the generate.cpp scope"
  echo "  check) and the client keeps a slot cap of 1 - the default path is byte-identical."
  echo "- per-arm boot expectations: an arm with STRATA_HELPER_PIPELINE_WINDOWS=1 and --pipeline-windows>=2"
  echo "  must NOT print the exclusion refusal; an arm without the env that asks for windows>=2 MUST print"
  echo "  it (the presence check); with --expert-helper-socket2 unset the armed path prints the one-channel"
  echo "  advisory (a warning, not a refusal).  A refusal is a RESULT to report, never a silent pass."
  echo "- arms: the stage-4 arm set is NOT yet written - it waits on the F3 arm-set investigation (an"
  echo "  MTP-draft tuple; the PIPE champion tuple cannot carry pipeline-windows).  The arm generator and"
  echo "  the window configs land with that investigation's proposal."
} > "$PIN/README.md"

( cd "$(dirname "$PIN")" && sha256sum "$(basename "$PIN")/strata-engine" "$(basename "$PIN")/strata-expert-helper-patient" ) > "$PIN/SHA256SUMS"

echo "stage4_makepin: pin=$PIN"
echo "  engine sha16=${ESHA:0:16} helper sha16=${HSHA:0:16} ldd_not_found=$LDD_MISSING"
