# Strata engine fork · milestone timeline

**16 Oct → 2 Dec 2026** · Qwen3.8-Flash-Next on two Radeon VIIs (gfx906), an RTX 3080 Laptop helper and 62 GiB of host RAM. All measurements below are from this machine.

| What the engine can do | Measured result |
| --- | --- |
| **Use both GPU brands** | The Radeons run the model; the NVIDIA card computes selected parts of it (“experts”). [First hardware test][helper] |
| **Resume a long conversation after restart** | **239,641 tokens** restored from disk in **32.7 s**. [Cache measurements][restore] |
| **Generate faster after a long prompt** | At 120k tokens: **35.4 → 41.9 → 42.3 tokens/s** with prompt help off → on → on with overlap. Two runs per setting. [Repeat tests][repeats] |

## 1 · Getting the engine onto the cards

| 2026 | Engine change | What the test showed |
| --- | --- | --- |
| **Oct 16–18** | [Ported the engine to Radeon VII][port]. Replaced NVIDIA-only build paths and carried the fixes into v0.1.45 on ROCm 6.1. | One optional matrix kernel built but slowed generation. It stayed off. [Port notes][merge] |
| **Oct 20–24** | [Ported the DFlash2 drafter to AMD][drafter]. A small model proposes tokens; the main model checks them. Wired it across both Radeons and kept it through the v0.2.3 merge. | The split engine could draft on real requests. Older logs showed the same stalls before DFlash2, ruling it out as their original cause. [Oct 24 log][oct24] |
| **Oct 28** | [Added a separate NVIDIA expert helper][helper]. If it disappears, the engine finishes its work on the CPU. | **1,972 rows verified**, zero timeouts or fallbacks in six samples. The first speed test was slightly slower with the helper: **33.40 vs 34.68 tokens/s**. |

## 2 · Faster replies, less memory, reusable conversations

| 2026 | Engine change | What the test showed |
| --- | --- | --- |
| **By Nov 2** | [Gave prompt reads their own helper channel][channels]. The engine could now send prompt work and generation work over separate connections. | Either channel could fail independently; a late prompt reply no longer had to hold up a generation request. |
| **Nov 3–4** | [Compared v0.2.10 with and without drafting and prompt help][stock]. Then [tuned prompt chunk size][chunks]. | Drafting explained the early generation gain (**35.0 vs 23.6 tokens/s** on cached replies); collecting data for the drafter slowed fresh reads. A 16k chunk helped 80k reads but cost speed on 18k prompts. |
| **Nov 4** | [Released host copies of experts already on the helper][relief]. Stopped re-reading experts that were still in memory. | **6.24 GiB** released. Generation recovered from **16.0 to 37.65 tokens/s**, near the **38.05** control; the engine’s anonymous RAM use fell from 47.4 to 42.1 GiB. |
| **Nov 6–7** | [Merged upstream v0.2.11 and checked the fork’s next-token predictions][quality]. | Same top choice at **all 4,995 test positions**; both builds scored **4.052** perplexity. This checks those predictions, not every possible reply. |
| **Nov 7–9** | [Streamed saved conversations to disk][disk] and [reduced the data sent to the helper][ipc]. Both changes went into use. | With matching builds, 8k prompts read **2.2% faster**, below the 5% target. The earlier 6.6% result did not hold. |
| **Nov 10–11** | [Moved layers and cached experts between cards][split]. Extended memory relief to more expert copies. | The two model packs needed different splits. Releasing more memory at startup alone did not make the engine faster during generation. [Memory trials][occupancy] |
| **Nov 12–18** | [Varied how many tokens the drafter proposed][spec] and [compared three engine builds][three]. | Higher draft acceptance did not guarantee faster replies. Across 54 requests, no build won overall; the two newest tied on long-context generation. |
| **Nov 19–22** | [Built a managed RAM pool for experts and fixed a leak][pool]. Separately, [limited look-ahead slots to each card’s free memory][long]. | A **239,663-token** prompt that used to read fully and produce **zero** tokens now answered. The cache reused **240,158 tokens in 393 ms** on the same boot; restart recovery took **32.7 s**. [Cache tests][restore] |

## 3 · Finding the long-context faults and testing the helper again

| 2026 | Engine change | What the test showed |
| --- | --- | --- |
| **Nov 23** | [Ran and promoted the v0.2.18 port][port18] with the fork’s drafter, helper and cache. | It answered a 240k prompt and matched the fork on the quality test. The runs used different memory settings, so they did **not** establish a port speedup. |
| **Nov 24–28** | [Tried smaller memory pages][pages], then [staged GPU transfers and protected restores][batch]. | The page change passed short tests but still crashed during repeated saves and restores. Later faults hit **both cards**, including one with ample free host RAM. [Fault comparison][faults] |
| **Nov 29** | [Changed how the engine fills its RAM pool on a cold start][cold]. It now leaves room for active work and reads several expert groups ahead. | The promoted build loaded **7,879 pairs (14.86 GiB)** without refusing a fill. |
| **Nov 30–Dec 1** | [Preserved the live conversation when reasoning ends][seam]. After eight GPU copy faults, [routed transfers from the RAM pool through a pinned buffer][copy]. | The faulting page was **still in RAM**; the GPU had lost its mapping. The fixed build ran **13.1 hours** without that fault. A separate GPU reset still occurred. [Follow-up][ports] |
| **Dec 2** | [Measured which expert data the helper could supply][supply], then [overlapped helper requests with prompt processing][promotion]. The overlap setting went into production. | The helper held **under 1%** of missing data on the measured cold read, so that supply idea was dropped. At 120k, most of the generation gain came from **enabling prompt help**; overlap added little. The Q8_K format slowed generation at 120k and stayed off. At 200k the overlap results varied widely. [Repeat tests][repeats] |

**Still open at the cutoff:** [overlapping two generation windows while the helper is active][next]. The prompt-overlap result above does not establish a speedup for this separate engine change.

[port]: https://github.com/milpster/strata-dflash2-gfx906-mixed-rocm-cuda/commit/05d4e9be1ac066f3c4f82099e4956b3a772de337
[merge]: journal/JOURNAL-2026-10-24-strata-merge-prep.md
[drafter]: docs/DFLASH2_INCO.md
[oct24]: JOURNAL.md#2026-10-24
[helper]: docs/MIXED_GPU_HELPER.md
[channels]: docs/MIXED_GPU_HELPER.md#two-channels-opt-in
[stock]: bench/ab-v0210/out/RESULTS.md
[chunks]: bench/ab-v0210/out/RESULTS-window2.md
[relief]: bench/ab-v0210/out/RESULTS-relief-fix.md
[quality]: JOURNAL.md#2026-11-07--teacher-forced-yardstick-re-run-on-v0211-perfect-pass-incl-ppl
[disk]: journal/disk-cache-streaming-2026-11-07.md
[ipc]: journal/mixed-ipc-pcie-ab9-2026-11-09.md
[split]: journal/iq3s-champion-config-2026-11-10.md
[occupancy]: journal/ram-relief-night-2026-11-11.md
[spec]: notes/2026-11-14-xxs-spec-sweep-results.md
[three]: bench/ab-v0210/rpcprof/gpu-rounds/CHAMPIONS-RESULTS-20261118.md
[pool]: journal/pool-admission-fix-2026-11-21.md
[long]: README.md#the-240k-no-output-bug-closed
[restore]: README.md#conversation-cache-park-and-restore
[port18]: CHAMPION.md#promoted-2026-11-23-1250-operator-order-the-0218-port-serves-prod
[pages]: journal/promotion-pool-nohuge-2026-11-24.md
[batch]: bench/fault-va/out/champion-promotion-2026-11-28.md
[faults]: journal/fault-and-slowdown-2026-11-28.md
[cold]: bench/fault-va/out/champion-promotion-2026-11-29.md
[seam]: https://github.com/milpster/strata-dflash2-gfx906-mixed-rocm-cuda/blob/36600e424094b144a69d71fe326fb76cda913149/bench/fault-va/out/seam-promotion-2026-11-30.md
[copy]: https://github.com/milpster/strata-dflash2-gfx906-mixed-rocm-cuda/blob/36600e424094b144a69d71fe326fb76cda913149/bench/fault-va/out/poolfix-promotion-2026-11-30.md
[ports]: https://github.com/milpster/strata-dflash2-gfx906-mixed-rocm-cuda/blob/36600e424094b144a69d71fe326fb76cda913149/CHAMPION.md
[supply]: https://github.com/milpster/strata-dflash2-gfx906-mixed-rocm-cuda/blob/36600e424094b144a69d71fe326fb76cda913149/bench/fault-va/out/helper-stage1-measure-window-2026-12-02.md
[promotion]: https://github.com/milpster/strata-dflash2-gfx906-mixed-rocm-cuda/blob/36600e424094b144a69d71fe326fb76cda913149/bench/fault-va/out/champion-promotion-pipe-2026-12-02.md
[repeats]: https://github.com/milpster/strata-dflash2-gfx906-mixed-rocm-cuda/blob/36600e424094b144a69d71fe326fb76cda913149/bench/fault-va/out/helper-stage3-window-addendum-2026-12-02.md
[next]: https://github.com/milpster/strata-dflash2-gfx906-mixed-rocm-cuda/blob/36600e424094b144a69d71fe326fb76cda913149/bench/fault-va/out/helper-pp-tg-viability-plan-2026-12-01.md
