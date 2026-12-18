#!/bin/bash
for p in 502446 502001 501208 501086 501077 21043; do
  echo "===== PID $p ====="
  if [ ! -d "/proc/$p" ]; then echo "PID $p GONE"; continue; fi
  ps -o pid=,ppid=,pgid=,stat=,lstart=,etime=,comm= -p "$p"
  grep -E '^(PPid|Threads|Name|State):' "/proc/$p/status"
  echo "--- cmdline args ---"
  tr '\0' '\n' < "/proc/$p/cmdline" | sed 's/^/  ARG /'
  echo "--- cwd ---"
  readlink "/proc/$p/cwd"
  echo "--- exe ---"
  readlink "/proc/$p/exe"
  sha256sum "/proc/$p/exe"
  stat -L -c 'EXE_SIZE %s %n' "/proc/$p/exe"
  echo "--- env subset ---"
  tr '\0' '\n' < "/proc/$p/environ" | grep -E '^(LD_LIBRARY_PATH|HSA_OVERRIDE_GFX_VERSION|CUDA_VISIBLE_DEVICES|HIP_VISIBLE_DEVICES|OMP_NUM_THREADS|VIRTUAL_ENV|PATH)=' | sed 's/^/  ENV /'
  echo
done
