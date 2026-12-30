# W4 common environment, plan 2.1. Source this, then set the per-boot overrides named in W4_RUN_ORDER.txt.
export NC_EV=/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave
export NC_PROBE=0 NC_CTX=262144 NC_PROMOTE=3 NC_VRAM_RESERVE_GB=1.0 NC_HOST_TOTAL_GB=20
export NC_MEMORY_MAX_GB=22 NC_MEMORY_MIN_GB=22 NC_MEMORY_SWAP_MAX_GB=0 NC_MEMAVAIL_MIN_MIB=16384
export NC_EXTRA_ARGS='--host-experts-gb 22 --chunk 8192'
export NC_SUPERCHUNK=0
export NC_ABORT_FLOOR_MIB=2048
export STRATA_NC_STREAM_STATS=1
unset CUDA_VISIBLE_DEVICES
unset STRATA_NC_ROCBLAS_TUNING
unset STRATA_NC_ROCBLAS_VERBOSE
unset STRATA_NC_STREAM_STATS_DECODE
unset STRATA_NC_MXFP4_FIXED_TRIP
unset STRATA_NC_DSA_PROBE
W4=/mnt/srcds/land-nemochonk/merge/out/window_binaries_20261231_wave4_build6/standalone_gfx906_build/strata-nemochonk
W4_COMMIT=3cb0a03ea413cd43e80bb789529a6132e214692b
W4_SHA=1a5aad723d1e47661963db20a5d33399bb5b812d9e7089d8dd27288171c24fa4
W3=/mnt/srcds/land-nemochonk/merge/out/window_binaries_20261230_wave3/standalone_gfx906_build/strata-nemochonk
W3_COMMIT=84d8e9b0f7531bdf529bbf56ff4fd1b922c52be9
export W4 W4_COMMIT W4_SHA W3 W3_COMMIT
