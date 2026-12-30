W3 prefill measured wave, 2026-12-30 02:21-06:05. Owner gfx906-w3, port 8010, CPUs 0-2,4-7, prod 8009 untouched.
Full report: out/nemochonk_window_20261230_w3_prefill_measured_wave/FINAL_REPORT_w3_prefill_measured_wave.txt
Leg table: out/nemochonk_window_20261230_w3_prefill_measured_wave/legs_table.csv (33 rows)

IDENTITY: binary 9f76a5a2 (commit 84d8e9b0), engine tree 4534d9fe at lock. Post-lock fix-lane edit to nc_engine.cu
(level-2 timer segfault) moved the tree to b9574750; no leg ran post-fix code and no rebuild happened in-window.

BASIS: every number is the summary (usage-block) prompt_per_second over prompt_tokens, including the 2-token
template tail. The engine's [nc-stream] chunk basis reads 0.6-1.6 pct higher; it is labelled wherever used and the
full reconciliation is in FINAL_REPORT section 3. Warm-up legs are excluded from every headline.

HEADLINE: 16k prefill 118.637 (B0) -> 134.441/134.588 (read ring on), +13.3/+13.5 pct. 120k depth 136.682.
8k B0 115.463 -> ring on 133.410, +15.5 pct.
Q1 read ring RESPONDS: 16k byte-identical arm-b pair 135.372 -> 121.359 s, -14.013 s (-10.35 pct), read_bytes
0.000 pct and streamed_experts 0.000 pct. Mechanism is overlap: cold_read 34.6 s -> 0, reader_read 68.1 s,
reader_repack 13.5 s, engine wait 1.66 s. 8k -8.4 s (-12.09 pct).

NOT MEASURED: B1/B1b timer levels 2/3 and Q2 (MoE expert share) because STRATA_NC_STREAM_STATS=2 segfaults in
NcEngine::load (nc_engine.cu:6647 reads impl_->blocks[b].spec; blocks resized only at :6747; fault 0x10 =
0x31b8-0x31a8). Fixed in source post-lock. Also absent from the binary: STREAM_STATS_DECODE, [nc-decode],
[nc-cpu], [nc-layer], --nc-read-cpu-threads. MXFP4_GROUP_TOKENS and STAGE_HOST_MISS had no boot in this matrix.
B2 norepack NOT RUN (clock). REG NOT RUN (110-min cutoff 05:31:58 passed during QS2).

ARMS: F3 determinism loads, residency exactly as predicted (6/5 slots per MoE layer, 158/139), costs -17.34 pct of
which -18.45 is the deterministic accumulate and about -2 the table. DET opt-out is faster by +2.71 pct at 16k and
+5.14 pct at 8k, so the three default-ON fixes cost that much prefill. B6 D-a +2.00 pct (inside its own 1.61 pct
spread, weak positive), D-b2 -0.22 pct (neutral). DEC 8k decode 17.84 tok/s with the lookup draft, 80k 8.87.

QS2 (Oracle ruling 05:45): both FP16 arms clear dPPL, KL both directions, KL p99 and NaN. Top-1 is INCONCLUSIVE,
not an arm failure: C0 top-1 disagreement 0.989 pct makes T'=max(T,3N0) move the bar to 97.033 pct and both Wilson
lower bounds clear it. THREE script defects handed to the fix lane: top-1 substitution applied only for a2; the
floor-arm early return that leaves base_b reading FAIL in qs1_compare.json (the floor meeting itself); and the a1
arm-live regex (it expects f16_f32; the binary prints "f16 operands, f32 C"). Detail in FINAL_REPORT section 5.
No quality PASS claimed. *_fixed.json land after the window.

DEC READ PER TOKEN, corrected: the decode-only read is 22.140 GB at 8k over 204 steps and 138.272 GB at 80k over
72 steps, i.e. 108.53 MB/step (21.62 MB per completion token) and 1920.45 MB/step (270.06 MB per token). Earlier
figures 47.24 and 546.17 MB/token divided the whole-leg read including the prefill and are withdrawn.

120k PROBE: cold_read_ms is 0.000 but read_wait_ms is 8186.961, not 0; readers did 432 s of read and 93.5 s of
repack. Two bases quoted: summary 136.682, chunk 136.837. The leg has 2 [nc-stream] rows (PREFILL + TAIL).

GATES: min MemAvailable 10388 MiB, headroom 925/950 MiB, card2 kernel lines 105, 0 resets, 0 monitor aborts,
0 oom_kill after the cap fix, every scope swap 0, every leg cached_tokens 0. Prod 8009 healthy at every stop and
verified with a real completion at close. Lock released owner=none 06:05:49, 8010 free.

INCIDENT: class 22 (and class 20k) inherit NC_MEMORY_MAX_GB=22 from class 20, but their arenas are 18.03/18.26 GiB
and the first ring boot was cgroup-OOM-killed at 21.94 GiB anon. Both class-22 boots and the 120k probe ran
MemoryMax=26G (host total still 22, chunk 8192, ring 6, reserve 1.0); load line proves the measurement unchanged.
FAILURE_class22_cgroup_oom_max22.txt

HARNESS DEFECT: "same requests modulo the tag nonce" cannot support a byte-identity gate: B0's own 8k pair differs
4.671 pct in read_bytes from the nonce alone. The ON boot read byte copies (sha256 equal) of the OFF files; arm b
matched exactly, arm a differs 0.125 pct because routing is not bit-reproducible (rule 55). Judged on arm b.
