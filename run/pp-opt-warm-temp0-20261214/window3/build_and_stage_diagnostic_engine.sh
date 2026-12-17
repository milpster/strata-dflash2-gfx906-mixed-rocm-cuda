#!/usr/bin/env bash
set -uo pipefail

STAGE=start
fail() { echo "FAILED[${STAGE}]: $*" >&2; exit 1; }
stage() { STAGE="$1"; echo; echo "======== ${STAGE}"; }

REPO=/mnt/srcds/Strata
WT=/mnt/srcds/Strata-wt-diagnostic-loan-zero
BRANCH=warm-loan-zero-diagnostic
BASE_COMMIT=0e8782e2b574a65fd05c2f5512bcb03149dfa5ae
BUILD="${WT}/build-warm-divergence-gfx906"

WINDOW_DIR=/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3
OLD_PIN="${WINDOW_DIR}/candidate-pin-warm-repeat-0e8782e2"
PIN="${WINDOW_DIR}/candidate-pin-warm-divergence-diagnostic-0e8782e2"
LOG_DIR="${WINDOW_DIR}/logs"
STAMP=$(date +%Y%m%d_%H%M%S)
BUILD_LOG="${LOG_DIR}/diagnostic_engine_build_${STAMP}.log"
CONFIGURE_LOG="${LOG_DIR}/diagnostic_engine_configure_${STAMP}.log"
PROOF="${LOG_DIR}/diagnostic_engine_postbuild_${STAMP}.txt"
MANIFEST="${PIN}/diagnostic_engine_build_manifest.txt"

ROCM=/opt/rocm-6.1.0
XNACK=/home/srcds/rocm-gfx906-xnack
HIP_CC="${ROCM}/llvm/bin/clang++"
GCC_DIR=/usr/lib/gcc/x86_64-linux-gnu/15
RUNTIME_LIBS="${XNACK}/lib:${ROCM}/lib"
HSA_VALUE=9.0.6
SERVING_PORT=8009
JOBS=4
ENGINE="${BUILD}/strata"
HELPER_NAME=strata-expert-helper
BUILD_TOKEN=build-warm-divergence-gfx906

echo "diagnostic engine build and stage: gfx906 engine for the warm-divergence patch"
echo "started $(date '+%Y-%m-%d %H:%M:%S') on $(hostname)"
echo "worktree ${WT} branch ${BRANCH}"
echo "build ${BUILD}"
echo "new pin ${PIN}"

stage "STAGE 1/6 preconditions"
mkdir -p "${LOG_DIR}" || fail "LOG DIR FAILED: cannot create ${LOG_DIR}, so no build log could be kept."
echo "check: patch worktree exists at ${WT}"
[ -d "${WT}" ] || fail "PATCH WORKTREE MISSING: ${WT} does not exist. Create it with: git -C ${REPO} worktree add -b ${BRANCH} ${WT} ${BASE_COMMIT} and apply the reviewed patch there."

echo "check: branch ${BRANCH} exists in ${REPO}"
git -C "${REPO}" show-ref --verify --quiet "refs/heads/${BRANCH}" || fail "PATCH BRANCH MISSING: ${BRANCH} is not a branch in ${REPO}. There is no reviewable source to build, so this stops here."

echo "check: ${WT} is on branch ${BRANCH}"
WT_BRANCH=$(git -C "${WT}" rev-parse --abbrev-ref HEAD 2>/dev/null) || fail "WORKTREE UNREADABLE: cannot read the current branch of ${WT}."
[ "${WT_BRANCH}" = "${BRANCH}" ] || fail "WORKTREE ON WRONG BRANCH: ${WT} is on '${WT_BRANCH}', expected '${BRANCH}'. Building the wrong source tree would produce a pin with the wrong provenance."

echo "check: ${WT} has no modified or untracked files"
DIRTY=$(git -C "${WT}" status --porcelain 2>/dev/null) || fail "WORKTREE STATUS FAILED: git status did not complete inside ${WT}."
[ -z "${DIRTY}" ] || fail "WORKTREE NOT CLEAN: ${WT} has uncommitted changes, so the pin would not match any commit. Commit or discard them, then rerun. First entries: $(printf '%s' "${DIRTY}" | head -5 | tr '\n' ' ')"

echo "check: the reviewed patch is present on top of ${BASE_COMMIT}"
WT_HEAD=$(git -C "${WT}" rev-parse HEAD 2>/dev/null) || fail "WORKTREE HEAD UNREADABLE: cannot read HEAD of ${WT}."
if [ "${WT_HEAD}" = "${BASE_COMMIT}" ] && [ "${STRATA_DIAG_ALLOW_UNPATCHED:-0}" != "1" ]; then
  fail "PATCH NOT APPLIED: ${WT} HEAD is still the base commit ${BASE_COMMIT}, so the binary would be the unpatched baseline and useless for a diagnostic window. Commit the reviewed patch first. Set STRATA_DIAG_ALLOW_UNPATCHED=1 only if you deliberately want an unpatched baseline pin."
fi
echo "  source commit ${WT_HEAD}"

echo "check: ROCm 6.1.0 tree present at ${ROCM}"
[ -d "${ROCM}" ] || fail "ROCM 6.1.0 MISSING: ${ROCM} does not exist. This box links and runs gfx906 only against the 6.1.0 userspace; /opt/rocm is not a substitute."
[ -x "${HIP_CC}" ] || fail "ROCM 6.1.0 COMPILER MISSING: ${HIP_CC} is not executable. The configure line pins this exact path."
[ -d "${ROCM}/include" ] || fail "ROCM 6.1.0 HEADERS MISSING: ${ROCM}/include does not exist, so the mandatory -isystem flag would point at nothing and clang would fall back to /usr/include/hip from the 7.x tree."
[ -d "${GCC_DIR}" ] || fail "GCC 15 INSTALL DIR MISSING: ${GCC_DIR} does not exist. Without that pin clang picks the gcc-16 libstdc++ and the HIP build fails on __normal_iterator."

echo "check: custom xnack rocblas tree present at ${XNACK}"
[ -d "${XNACK}/lib" ] || fail "XNACK ROCBLAS TREE MISSING: ${XNACK}/lib does not exist. The gfx906 Tensile kernels live only there."
[ -e "${XNACK}/lib/librocblas.so.4" ] || fail "XNACK ROCBLAS MISMATCH: ${XNACK}/lib/librocblas.so.4 is absent, so the expected soname librocblas.so.4 cannot resolve from that tree."

echo "check: verified old pin still passes its own SHA256SUMS"
[ -f "${OLD_PIN}/SHA256SUMS" ] || fail "OLD PIN UNVERIFIABLE: ${OLD_PIN}/SHA256SUMS is missing, so the helper to be staged cannot be trusted."
(cd "${OLD_PIN}" && sha256sum -c SHA256SUMS >/dev/null 2>&1) || fail "OLD PIN VERIFICATION FAILED: ${OLD_PIN} does not match its own SHA256SUMS. Restore the old pin before staging anything from it."

echo "check: new pin ${PIN} does not exist yet"
[ -e "${PIN}" ] && fail "PIN ALREADY EXISTS: ${PIN} is present, and this script never overwrites a pin. If that pin last passed sha256sum -c, use it as it stands. If it is incomplete, move it aside yourself, then rerun."
[ -w "${WINDOW_DIR}" ] || fail "WINDOW DIR NOT WRITABLE: ${WINDOW_DIR} is not writable, so the pin could not be created there."

echo "check: no second build directory carries this same intent"
OTHER_BUILDS=$(find "${WT}" -maxdepth 1 -type d -name 'build-warm-divergence-*' ! -path "${BUILD}" 2>/dev/null)
[ -z "${OTHER_BUILDS}" ] || fail "SECOND BUILD PATH: $(printf '%s' "${OTHER_BUILDS}" | tr '\n' ' ') exists alongside ${BUILD}. The build directory path is embedded in the binary, so a second -B for the same intent silently yields a different sha256. Remove the stray directory yourself, then rerun."

echo "check: any existing build directory is this same intent and unfinished"
if [ -d "${BUILD}" ]; then
  [ -f "${BUILD}/CMakeCache.txt" ] || fail "BUILD DIR NOT OURS: ${BUILD} exists without CMakeCache.txt, so it is not a tree this recipe made. Move it aside, then rerun."
  grep -q 'STRATA_HIP_GFX906:BOOL=ON' "${BUILD}/CMakeCache.txt" || fail "BUILD DIR DIFFERENT INTENT: ${BUILD} exists but is not a STRATA_HIP_GFX906 gfx906 tree. Move it aside rather than configuring over it."
  [ -x "${ENGINE}" ] && fail "BUILD ALREADY COMPLETE: ${ENGINE} already exists and is executable. This script refuses to clobber a good build. Stage or brief from what exists, or move ${BUILD} aside deliberately if you truly want a rebuild."
  echo "  resuming into the existing same-intent build directory"
fi

echo "check: no listener on port ${SERVING_PORT}"
if ss -ltn "sport = :${SERVING_PORT}" 2>/dev/null | grep -q "${SERVING_PORT}"; then
  fail "WINDOW STILL SERVING: something listens on port ${SERVING_PORT}, so the measurement window has not ended or prod is up. This script never stops a lane. Run ./stop-all.sh from ${REPO} after the window finishes, confirm its quiet check, then rerun."
fi

echo "check: no engine or helper process from a pinned tree is alive"
ALIVE=""
for d in /proc/[0-9]*; do
  [ -r "${d}/exe" ] || continue
  exe=$(readlink -f "${d}/exe" 2>/dev/null) || continue
  case "${exe}" in
    *candidate-pin-*|*pp-opt-warm*|*build-warm-divergence*) ALIVE="${ALIVE} ${d#/proc/}:${exe}";;
  esac
done
[ -z "${ALIVE}" ] || fail "ENGINE PROCESSES ALIVE:${ALIVE} . The measurement window is not over. Run ./stop-all.sh from ${REPO}, wait for its 20 s quiet check, then rerun. Kill logic stays in that on-disk script, never inline here."

echo "check: no live pair supervisor that would respawn a pair mid-build"
for state in "${REPO}"/run/*-supervisor.json; do
  [ -f "${state}" ] || continue
  sup=$(jq -r '.supervisor_pid // empty' "${state}" 2>/dev/null)
  if [ -n "${sup:-}" ] && kill -0 "${sup}" 2>/dev/null && grep -qa 'pair_supervisor[.]py' "/proc/${sup}/cmdline" 2>/dev/null; then
    fail "SUPERVISOR ALIVE: ${state} names live pair supervisor ${sup}, which would respawn its pair during the build. Run ./stop-all.sh first."
  fi
done

echo "check: the runtime library path resolves the three expected sonames before compiling"
for soname in libhipblas.so.2 libamdhip64.so.6; do
  [ -e "${ROCM}/lib/${soname}" ] || fail "RUNTIME SONAME MISSING: ${ROCM}/lib/${soname} does not exist, so the post-build ldd check could only fail."
done
echo "preconditions passed"

stage "STAGE 2/6 configure"
echo "configure uses the AGENTS.md MACHINE FACTS flag set verbatim, with -B fixed to ${BUILD}"
env PATH="${ROCM}/bin:${PATH}" cmake -S "${WT}" -B "${BUILD}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_HIP_GFX906=ON \
  -DSTRATA_ENABLE_HIP=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DCMAKE_HIP_COMPILER="${HIP_CC}" \
  -DCMAKE_PREFIX_PATH="${ROCM}" \
  "-DCMAKE_HIP_FLAGS=--gcc-install-dir=${GCC_DIR} -isystem ${ROCM}/include" \
  -DSTRATA_ENABLE_DFLASH2=ON \
  -DSTRATA_HAVE_DFLASH2=OFF \
  -DSTRATA_PREFILL_MMQ=OFF \
  -DSTRATA_BUILD_EXPERT_HELPER=OFF 2>&1 | tee "${CONFIGURE_LOG}"
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "CONFIGURE FAILED: cmake rejected this flag set. Read ${CONFIGURE_LOG}; the usual cause is a missing ROCm 6.1.0 or gcc-15 component, not the flags."

stage "STAGE 3/6 build target strata"
echo "concurrency ${JOBS}: this host has 16 logical CPUs, but HIP translation units are memory hungry and the box reports little free RAM, so ${JOBS} keeps the compile below the memory ceiling while still using several cores. Raise it only when free memory is ample."
echo "build log ${BUILD_LOG}"
cmake --build "${BUILD}" --target strata --parallel "${JOBS}" 2>&1 | tee "${BUILD_LOG}"
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "BUILD FAILED: target strata did not link. Read the tail of ${BUILD_LOG}. A link error naming a 7.x soname means configure resolved /opt/rocm instead of the 6.1.0 tree."

stage "STAGE 4/6 post-build proof"
[ -f "${ENGINE}" ] || fail "ENGINE MISSING: ${BUILD}/strata was not produced, so nothing can be staged."
[ -x "${ENGINE}" ] || fail "ENGINE NOT EXECUTABLE: ${ENGINE} exists without the execute bit."

ENGINE_SHA=$(sha256sum "${ENGINE}" | cut -d' ' -f1) || fail "ENGINE SHA FAILED: sha256sum could not read ${ENGINE}."
echo "engine sha256 ${ENGINE_SHA}"

CC_VERSION=$("${HIP_CC}" --version 2>/dev/null | head -1)
CMAKE_VERSION=$(cmake --version 2>/dev/null | head -1)
GIT_HEAD=$(git -C "${WT}" rev-parse HEAD)
echo "compiler ${CC_VERSION}"
echo "cmake ${CMAKE_VERSION}"
echo "source commit ${GIT_HEAD}"

echo "check: the -B basename is embedded in the binary"
if grep -a -q -F "${BUILD}" "${ENGINE}" 2>/dev/null; then
  EMBEDDED_MATCH="${BUILD}"
elif grep -a -q -F "${BUILD_TOKEN}" "${ENGINE}" 2>/dev/null; then
  EMBEDDED_MATCH="${BUILD_TOKEN}"
else
  fail "BUILD PATH NOT EMBEDDED: neither ${BUILD} nor ${BUILD_TOKEN} appears in ${ENGINE}, so the binary does not match this -B. Do not stage it."
fi
echo "  embedded build path marker ${EMBEDDED_MATCH}"

echo "ldd under the runtime library path, not bare ldd"
LDD_OUT=$(LD_LIBRARY_PATH="${RUNTIME_LIBS}" ldd "${ENGINE}" 2>&1)
LDD_RC=$?
[ "${LDD_RC}" -eq 0 ] || fail "LDD FAILED: ldd exited ${LDD_RC} on ${ENGINE}. Output: $(printf '%s' "${LDD_OUT}" | head -5 | tr '\n' ' ')"
printf '%s\n' "${LDD_OUT}" | grep -q 'not found' && fail "LDD REPORTS MISSING LIBRARIES: a dependency did not resolve under ${RUNTIME_LIBS}. Output: $(printf '%s' "${LDD_OUT}" | grep 'not found' | tr '\n' ' ')"
printf '%s\n' "${LDD_OUT}" | grep -Eq 'libhipblas\.so\.2 => /opt/rocm-6\.1\.0/lib/' || fail "WRONG HIPBLAS: libhipblas.so.2 does not resolve to ${ROCM}/lib. Anything else is a misbuild for this box."
printf '%s\n' "${LDD_OUT}" | grep -Eq 'libamdhip64\.so\.6 => /opt/rocm-6\.1\.0/lib/' || fail "WRONG AMDHIP64: libamdhip64.so.6 does not resolve to ${ROCM}/lib. Anything else is a misbuild for this box."
printf '%s\n' "${LDD_OUT}" | grep -Eq "librocblas\.so\.4 => ${XNACK}/lib/" || fail "WRONG ROCBLAS: librocblas.so.4 does not resolve to ${XNACK}/lib. The gfx906 Tensile kernels live only there."
if printf '%s\n' "${LDD_OUT}" | grep -Eq '/opt/rocm-6\.4|libhipblas\.so\.3|libamdhip64\.so\.7|librocblas\.so\.5'; then
  fail "FOREIGN ROCM PATH: ldd resolved a 6.4 or 7.x library, which bare ldconfig would hide. The binary is a misbuild and must not be staged."
fi
echo "ldd ok: libhipblas.so.2 and libamdhip64.so.6 from ${ROCM}/lib, librocblas.so.4 from ${XNACK}/lib"

echo "check: a diagnostic switch is present in the binary"
if grep -a -q -E 'STRATA_WARM_DIVERGENCE_TRACE|STRATA_WARM_PREFILL_ZERO_LOAN' "${ENGINE}"; then
  echo "  diagnostic environment name found"
elif [ "${STRATA_DIAG_ALLOW_UNPATCHED:-0}" = "1" ]; then
  echo "  WARNING: no diagnostic environment name found, continuing only because STRATA_DIAG_ALLOW_UNPATCHED=1"
else
  fail "DIAGNOSTIC SWITCH ABSENT: neither STRATA_WARM_DIVERGENCE_TRACE nor STRATA_WARM_PREFILL_ZERO_LOAN appears in ${ENGINE}, so this binary cannot emit trace records or a loan receipt. The patch is not in the built sources."
fi

{
  echo "diagnostic engine post-build proof"
  echo "time $(date '+%Y-%m-%d %H:%M:%S')"
  echo "source worktree ${WT}"
  echo "source branch ${BRANCH}"
  echo "source commit ${GIT_HEAD}"
  echo "base commit ${BASE_COMMIT}"
  echo "build directory ${BUILD}"
  echo "embedded build path marker ${EMBEDDED_MATCH}"
  echo "engine ${ENGINE}"
  echo "engine sha256 ${ENGINE_SHA}"
  echo "compiler ${CC_VERSION}"
  echo "cmake ${CMAKE_VERSION}"
  echo "build jobs ${JOBS} of 16 logical CPUs"
  echo "runtime library path ${RUNTIME_LIBS}"
  echo "runtime HSA_OVERRIDE_GFX_VERSION ${HSA_VALUE}"
  echo "ldd under the runtime library path"
  printf '%s\n' "${LDD_OUT}" | grep -E 'libhipblas|libamdhip64|librocblas'
  echo "reviewer condition A4, required before merge: record a CUDA compile check of the patched sources, or record explicitly that this host cannot and why. This gfx906 build does not discharge that rule for a default-off change."
} > "${PROOF}" || fail "PROOF WRITE FAILED: could not write ${PROOF}."
echo "proof written to ${PROOF}"

stage "STAGE 5/6 stage the new pin"
mkdir "${PIN}" || fail "PIN CREATE FAILED: mkdir ${PIN} returned non-zero. If it now exists, that is a pin to keep, not to overwrite."
mkdir "${PIN}/rpcw-hip" "${PIN}/rpcw-cuda" || fail "PIN SUBDIR FAILED: could not create rpcw-hip and rpcw-cuda under ${PIN}. The pin is incomplete; move ${PIN} aside yourself before rerunning."
cp "${ENGINE}" "${PIN}/rpcw-hip/strata" || fail "ENGINE COPY FAILED: ${PIN}/rpcw-hip/strata was not written. The pin is incomplete; move ${PIN} aside yourself before rerunning."
cp "${OLD_PIN}/rpcw-cuda/${HELPER_NAME}" "${PIN}/rpcw-cuda/${HELPER_NAME}" || fail "HELPER COPY FAILED: the verified old pin did not yield ${HELPER_NAME}. The helper is CUDA-only and is copied, never rebuilt here."
cp "${PROOF}" "${PIN}/" || fail "PROOF COPY FAILED: could not copy the post-build proof into ${PIN}."
(cd "${PIN}" && sha256sum "rpcw-hip/strata" "rpcw-cuda/${HELPER_NAME}" > SHA256SUMS) || fail "SUMS WRITE FAILED: could not write ${PIN}/SHA256SUMS."
(cd "${PIN}" && sha256sum -c SHA256SUMS) || fail "PIN VERIFICATION FAILED: ${PIN} does not match its own SHA256SUMS. Do not use this pin; investigate before any brief."

ENGINE_PIN_SHA=$(sha256sum "${PIN}/rpcw-hip/strata" | cut -d' ' -f1)
HELPER_PIN_SHA=$(sha256sum "${PIN}/rpcw-cuda/${HELPER_NAME}" | cut -d' ' -f1)

{
  echo "diagnostic engine pin manifest"
  echo "created $(date '+%Y-%m-%d %H:%M:%S')"
  echo "source worktree ${WT}"
  echo "source branch ${BRANCH}"
  echo "source commit ${GIT_HEAD}"
  echo "base commit ${BASE_COMMIT}"
  echo "build directory ${BUILD}"
  echo "build directory is embedded in the binary and must not change"
  echo "compiler ${CC_VERSION}"
  echo "cmake ${CMAKE_VERSION}"
  echo "build jobs ${JOBS}"
  echo "library identity libhipblas.so.2 and libamdhip64.so.6 from ${ROCM}/lib, librocblas.so.4 from ${XNACK}/lib"
  echo "runtime library path ${RUNTIME_LIBS}"
  echo "runtime HSA_OVERRIDE_GFX_VERSION ${HSA_VALUE}"
  echo "engine sha256 ${ENGINE_PIN_SHA}"
  echo "helper source ${OLD_PIN}/rpcw-cuda/${HELPER_NAME}"
  echo "helper sha256 ${HELPER_PIN_SHA}"
  echo "helper was copied, not rebuilt"
  echo "reviewer condition A4, required before merge: record a CUDA compile check of the patched sources, or record explicitly that this host cannot and why"
  echo "nothing here changes production config or the production launcher"
} > "${MANIFEST}" || fail "MANIFEST WRITE FAILED: could not write ${MANIFEST}."

echo "pin engine sha256 ${ENGINE_PIN_SHA}"
echo "pin helper sha256 ${HELPER_PIN_SHA}"

stage "STAGE 6/6 summary"
echo "================================================================"
echo "diagnostic engine built and staged"
echo "pin            ${PIN}"
echo "engine         rpcw-hip/strata           ${ENGINE_PIN_SHA}"
echo "helper         rpcw-cuda/${HELPER_NAME}  ${HELPER_PIN_SHA}"
echo "source commit  ${GIT_HEAD} on ${BRANCH}"
echo "build dir      ${BUILD}, embedded in the binary"
echo "libraries      hipblas 6.1.0, amdhip64 6.1.0, rocblas xnack, verified under ${RUNTIME_LIBS}"
echo "still required reviewer condition A4: a CUDA compile check of the patched sources before merge"
echo "production config and the production launcher were not touched"
echo "BUILD COMPLETE: the diagnostic pin is verified, and a window can now be briefed."
echo "================================================================"