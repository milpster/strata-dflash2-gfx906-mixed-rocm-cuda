#!/bin/bash
# C. helper shim: runs the real helper under an nsys launch session.
# Place a copy at <stage>/bin/rpcw-cuda/strata-expert-helper (launcher-shaped bin dir).
# The launcher starts it with "env -i", so only absolute paths and this file's own location
# are used. Fail-closed: any failed check exits non-zero and the launcher refuses the boot.
set -euo pipefail

NSYS=/usr/local/cuda/bin/nsys
SESSION=strata-helper-hw
EXPECT_NSYS="NVIDIA Nsight Systems version 2025.5.2.266"
EXPECT_HELPER=bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b

here=$(cd "$(dirname "$0")" && pwd)
stage=$(cd "$here/../.." && pwd)
real="$stage/real/rpcw-cuda/strata-expert-helper"
out="$stage/nsys"

fail() { echo "helper-nsys-shim: $*" >&2; exit 90; }
[ -x "$NSYS" ] || fail "nsys not executable at $NSYS"
"$NSYS" --version 2>/dev/null | head -1 | grep -qF "$EXPECT_NSYS" || fail "unexpected nsys version: $("$NSYS" --version 2>/dev/null | head -1)"
[ -x "$real" ] || fail "real helper not executable at $real"
got=$(/usr/bin/sha256sum -- "$real" | cut -d' ' -f1)
[ "$got" = "$EXPECT_HELPER" ] || fail "real helper sha256 $got != $EXPECT_HELPER"
mkdir -p "$out" || fail "cannot create $out"
if "$NSYS" sessions list -f plain 2>/dev/null | grep -qF "$SESSION"; then
  fail "session $SESSION already exists; run: $NSYS shutdown --session=$SESSION --kill=none"
fi

echo "helper-nsys-shim: launching $real under session $SESSION" >&2
exec "$NSYS" launch --session-new="$SESSION" --trace=cuda,nvtx,osrt --show-output=true --wait=all -- "$real" "$@"