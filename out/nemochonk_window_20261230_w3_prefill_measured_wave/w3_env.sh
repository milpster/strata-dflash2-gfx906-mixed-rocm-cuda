# W3 common environment, plan 5.1. Source this, then set the per-boot overrides named in RUN_ORDER_W3.txt.
export NC_EV=/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261230_w3_prefill_measured_wave
export NC_PROBE=0 NC_CTX=262144 NC_PROMOTE=3 NC_VRAM_RESERVE_GB=1.0 NC_HOST_TOTAL_GB=20
export NC_MEMORY_MAX_GB=22 NC_MEMORY_MIN_GB=22 NC_MEMORY_SWAP_MAX_GB=0 NC_MEMAVAIL_MIN_MIB=16384
export NC_EXTRA_ARGS='--host-experts-gb 22 --chunk 8192'
export NC_SUPERCHUNK=0
export NC_ABORT_FLOOR_MIB=2048
export STRATA_NC_STREAM_STATS=1
unset CUDA_VISIBLE_DEVICES
unset STRATA_NC_ROCBLAS_TUNING
unset STRATA_NC_ROCBLAS_VERBOSE
W3=/mnt/srcds/land-nemochonk/merge/out/window_binaries_20261230_wave3/standalone_gfx906_build/strata-nemochonk
W3_COMMIT=84d8e9b0f7531bdf529bbf56ff4fd1b922c52be9
W2=/mnt/srcds/land-nemochonk/merge/out/window_binaries_20261229_superchunk/standalone_gfx906_build/strata-nemochonk
W2_COMMIT=5d267d616cfd6bdcdf09f0a710430493ebc1e5a4
export W3 W3_COMMIT W2 W2_COMMIT