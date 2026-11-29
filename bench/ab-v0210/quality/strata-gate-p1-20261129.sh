#!/usr/bin/env bash
# quant_quality exe wrapper for quality gate arm P1: the pin binary under the runtime
# ROCm resolution (a bare subprocess loads a mismatched system ROCm).
exec env LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib \
  HSA_OVERRIDE_GFX_VERSION=9.0.6 \
  /mnt/srcds/Strata/run/champion-pin-20261129/rpcw-hip/strata "$@"
