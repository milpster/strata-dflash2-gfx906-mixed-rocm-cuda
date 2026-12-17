#!/usr/bin/env bash
# port-helper.sh - launch the port's expert helper (58c3ae02) on the trial sockets.
# The --experts path must be RELATIVE (the helper joins it onto the pack dir).
set -u
PT=/mnt/srcds/Strata-wt-0218
cd "$PT"
pgrep -f 'build-cuda-helper/strata-expert-helper' | xargs -r kill 2>/dev/null; sleep 1
rm -f run/trial-spill40.sock run/trial-spill40-2.sock
CUDA_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=-1 exec "$PT/build-cuda-helper/strata-expert-helper" \
  --pack /mnt/srcds/ai/iq3xxs-ud \
  --experts ../Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf \
  --device 0 --slots 4600 --reserve-mib 64 \
  --timeout 63115200000 --begin-timeout 63115200000 \
  --socket /mnt/srcds/Strata-wt-0218/run/trial-spill40.sock --fill-mib 0 \
  --socket2 /mnt/srcds/Strata-wt-0218/run/trial-spill40-2.sock
