# Handoff: diagnose slow Strata prompt processing on GUAM

**Goal:** Identify what limits prompt processing (PP) for the out-of-RAM Swift-1.5 model, then recommend the smallest engine change worth testing. Start with the existing logs and source. Leave the live service, benchmark settings, and storage configuration alone.

## Evidence so far

| Observation | What it establishes |
|---|---|
| NVMe readahead went from **128 KiB to 4 MiB**; the operator saw **no PP speedup**. | That tuning did not help this run. Weight-read stalls are still possible. |
| Raw NVMe `fio`: **1,796 MiB/s** sequential at QD1, **2,348 MiB/s** at QD32, **2,121 MiB/s** for random 128 KiB at QD16. The operator previously saw **1,000–1,500 MB/s** peaks during PP. | The synthetic tests establish throughput for those workloads. The live samples were too short to show whether PP waits on disk. |
| Chunk 16: **8,192 tokens**, **18.706 s wall**, **18.076 s `experts_host`**. | Audit this timer first. It may include waits, copies, or GPU work. The earlier **756 MiB/s** figure was calculated from logged blob bytes; it was not a measured transfer rate. |
| A nearby **17.023 s GPU profile** shows **8.124 s in expert matrix multiplies** and **1.066 s in dequantization**. | This is the largest directly timed GPU cost in that record. Its correspondence to chunk 16 is unverified. Don’t subtract the two timings or infer the CPU/GPU split from them. |

The expert-pool counters are also unverified: establish their units and scope before using them to rule out disk reads. Keep RAID out of this investigation: `/dev/sdb` is the live `/home` filesystem, and the model files are already on NVMe under `/mnt`.

## Where to pick up

- **Run directory:** `/mnt/srcds/Strata/run/loop-speed-readahead-20261212/runs/pp_readahead_20261212`. Read `evidence/engine.log`, `window-config.json`, and `records/`.
- **Pinned engine:** `/mnt/srcds/Strata/run/loop-speed-readahead-20261212/pins/loop-two-pass/rpcw-hip/strata`. Confirm the source revision behind this binary before citing code. No engine changes were made in this investigation.

## Next steps

1. **Audit the timers in source.** Find where `experts_host`, `host staging`, GPU timings, and pool hit/miss counters are recorded. Identify which timers overlap and which synchronization calls they include.
2. **Trace one slow prefill chunk end to end.** Align GPU kernels and idle gaps with host CPU work and waits, actual transfer bytes and copy time, and major faults and block reads. If host work dominates, measure DRAM traffic before calling it a RAM-bandwidth limit. If GPU work dominates, check expert batch sizes and repeated dequantization first.
3. **Return a ranked recommendation.** Give the critical-path breakdown, file-and-line evidence for the top one or two candidates, and the PP metric that would verify a change. Use the existing benchmark protocol and compare like-for-like prompt, context, cache state, GPU placement, and loop settings.
