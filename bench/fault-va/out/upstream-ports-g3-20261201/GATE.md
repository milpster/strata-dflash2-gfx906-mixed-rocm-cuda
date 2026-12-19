# upstream-ports G3 — logprob-TSV quality gate 2026-12-01

Campaign upstream-ports-2026-11-30. G3 = teacher-forced logprob parity of the CANDIDATE engine vs the
CHAMPION engine on the same pack: the compute-side twin of G4's default-path byte-identity. Prod DOWN
(operator window, granted 02:38); no boots, no :8009 contact, the passive sampler pid 333724 untouched.

VERDICT: **PASS** — the run-mode TSVs are **byte-identical** (sha d6d875bc…, both arms, 4995 positions,
5/5 segments, top-1 100%, KL 0.00000), and the full-vocab prompt path sits at the champion binary's own
run-to-run noise floor (mean KL 0.00000, max 5e-5, top-1 100%). No port-attributable divergence [M].

## Arms

| arm | engine pin | sha256 | config |
|---|---|---|---|
| A CHAMPION | run/champion-pin-20261130-poolfix/rpcw-hip/strata | b118f63c450853f29ab4ec32b2011bfecafab573285e498c36ef3e9b1a0d988e | qqG3-CHAMPION.json |
| B CANDIDATE | run/candidate-pin-20261201-upstream-ports/rpcw-hip/strata | 6e2b48f45d26fa2095c61909dd7d6f574d058fe7cab9b3a9a7a5f951a9bca70c | qqG3-CANDIDATE.json |

Sha re-verified in the runner immediately before each start (exit 3 on mismatch, never taken) [M].
The two configs are asserted identical in args, env, cwd, tokenizer, lib_dirs — only "exe" differs
[make_g3_configs.py asserts it; printed "arms identical except exe: OK"] [M].

Config derivation (bench/fault-va/out/upstream-ports-g3-20261201/make_g3_configs.py): base = the promoted
champion's prod config prod-config-champion-20261130-poolfix.json, narrowed by ONE drop list applied
identically to both arms, because the yardstick cannot take those tokens [M]:

| dropped from the prod args | why |
|---|---|
| --expert-cache, --prefill, --max-context, --kv, --kv-resident, --pcie-frac, --suffix-draft, --conversation-cache-mib | tools/quant_quality.py owns/replaces them (FIXED + DROP_VALUE): experts on the CPU (1 slot), fp16 kv, --prefill 512, teacher-forced --short-read |
| --vision, --expert-cache auto | DROP_FLAG / DROP_VALUE |
| --expert-helper-slots 4600, --expert-helper-ram-relief, --expert-helper-ram-relief-packs, --expert-helper-relief-hot-mib 2048, --expert-helper-relief-arena-cap-mib 4096 | the socket lives in the launcher's JSON field expert_helper_socket, not in args; quant_quality passes args only, and generate.cpp:5256 REFUSES --expert-helper-ram-relief with no socket (exit 2) [D]; the yardstick's fixed layer is "no helper" |
| --dflash + --dflash-block 7 | no drafts in the yardstick's layer (make_qq_configs.py precedent); scored logits are the target model's |
| --conversation-cache-dir/-disk-mib/-disk-ram-mib/-disk-idle-save/-ram-mib/-min-tokens/-park-gain/-evict-page-cache | opt-in disk/RAM tiers; the run is hermetic and must not write prod's staged cache (run/prod-staged-fix-cache) |

Kept from prod: --pack /mnt/srcds/ai/iq3xxs-ud (the XXS pack), the 4 native-dense shards, PLE, the expert
profile, --spec 5/--spec-min-p 0.5, --vram-reserve-mib 256/--vram-reserve-later-mib 192, --expert-cache-cpu-order,
--prompt-cache-spread, --kv-resident-mib 4096, and the **whole prod env block** unchanged (quant_quality's
FIXED_ENV then pins STRATA_ROUTE_TAIL_SKIP=0, STRATA_PREFILL_CPU_SHARE=0, STRATA_PCIE_FRAC_DEFAULT=old in both
arms) [M cpp args in CHAMPION.tsv.seg.json]. cwd = /mnt/srcds/Strata for both (every model path is absolute).

## Commands and results

Runtime env per the machine facts in both runners: LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib,
HSA_OVERRIDE_GFX_VERSION=9.0.6. One engine at a time, sequential; the runner refuses to start while another
rpcw-hip/strata is alive (exit 4) [M].

| step | command | exit | wall | segments | positions | VmHWM |
|---|---|---|---|---|---|---|
| A run | g3_run_arm.sh CHAMPION -> quant_quality.py run --config qqG3-CHAMPION.json --out out/CHAMPION.tsv --ids data/quant_quality/v1/set.ids.json | 0 | 22:25.86 | code 251.3s, docs 272.0s, english 260.1s, multilingual 260.8s, agent 269.7s (5/5) | 4995 | 34,199,340 kB |
| B run | same, qqG3-CANDIDATE.json -> out/CANDIDATE.tsv | 0 | 21:33.65 | 242.3 / 258.5 / 247.5 / 247.7 / 269.9 s (5/5) | 4995 | 34,209,872 kB |
| A prompt | g3_prompt_arm.sh CHAMPION -> quant_quality.py prompt --out out/prompt-CHAMPION | 0 | 6:02.80 | 20 prompts (5 segs x 256/512/768/1000) | full vocab | 35,098,492 kB |
| B prompt | same, CANDIDATE -> out/prompt-CANDIDATE | 0 | 6:09.22 | 20 prompts | full vocab | 35,097,288 kB |
| determinism control | A prompt re-run (identical binary+config), same dir | 0 | 6:06.26 | 20 prompts | full vocab | 35,114,704 kB |
| A prompt memory (run 2) | used for the memory table below (run 1's sampler log was overwritten by the control) | - | - | - | - | - |

Primary numeric form (the plan's G3): `quant_quality.py compare out/CHAMPION.tsv out/CANDIDATE.tsv --segments`

| run | segment | pos | top-1 | KL | PPL |
|---|---|---|---|---|---|
| CANDIDATE | code / docs / english / multilingual / agent | 999 each | 100.00% each | 0.00000 each | 1.999 / 9.590 / 4.114 / 2.687 / 4.390 |
| CANDIDATE | all | 4995 | 100.00% | 0.00000 | 3.924 |

Byte form (stronger than the numeric form): `sha256sum` + `cmp` on the two TSVs — **identical**,
d6d875bc966199a2f080bd27ab17428cb10e5e435ae54f9e5cd55bcafac73acf, 4995 lines each, 0 differing lines [M].
Self-compare control (A vs A) gives exactly 100% / KL 0.00000, so the compare is exact at this scale [M].
Sensitivity control (informational): Q8_0 ref out/A.tsv vs CHAMPION = top-1 86.81%, KL 0.14880, PPL 4.115 vs
3.924 — the yardstick does see a real quant delta on this pack, so the 0.00000 above is not a dead instrument [M].

Full-vocabulary prompt path (`quant_quality.py pcompare out/prompt-CHAMPION out/prompt-CANDIDATE`):

| reference | run | prompts | top-1 | KL mean | median | max | first.* byte diffs |
|---|---|---|---|---|---|---|---|
| CHAMPION run 1 | CANDIDATE | 20 | 100.00% | 0.00064 | 0.00000 | 0.01266 | first.7, first.15 |
| CHAMPION run 2 (same binary, identical config) | CANDIDATE | 20 | 100.00% | 0.00000 | 0.00000 | 0.00005 | first.15 |

**Read of the prompt path:** the champion binary is not bit-reproducible there. Two runs of the SAME champion
binary and config, against the SAME fixed candidate artifact, give different DIFF sets ({7,15} then {15}) and a
max KL two orders apart (1.27e-2 then 5e-5); the only thing that changed is the reference run itself, so the
champion's own logits moved [M, transitive — the candidate files were not rewritten between the two pcompares].
The candidate sits on the low end of that noise: mean KL 0.00000, max 5e-5, top-1 100%. No port-attributable
divergence; the prompt-path residual is float-level prefill reduction-order noise, and its attribution is to the
harness/binary nondeterminism, not to the port [D from the control pairs].
The teacher-forced run mode — the plan's actual G3 criterion — is deterministic and byte-identical [M].

## Memory trail (G7 discipline: every leg with its memory cost)

| leg | min MemAvailable | max swap used | max VRAM card0 | max VRAM card1 |
|---|---|---|---|---|
| A run (258 samples) | 19,291 MiB | 4,036 MiB | 5,756 MiB | 12 MiB |
| B run (249 samples) | 19,195 MiB | 4,022 MiB | 5,757 MiB | 12 MiB |
| A prompt (71 samples, run 2) | 18,334 MiB | 3,999 MiB | 6,936 MiB | 11 MiB |
| B prompt (71 samples) | 18,311 MiB | 3,999 MiB | 6,936 MiB | 11 MiB |

Sampler: mem_sampler.sh, 5 s rows (/proc/meminfo + rocm-smi), stopped by its parent through the pid it recorded
(no pattern kills). VmHWM from /usr/bin/time -v around each engine, via quant_quality --wrap.
Boot-state confounds named: prod down (operator window) and both VIIs drained to ~10 MB before the first start [M
rocm-smi]; SwapFree 96.53 GB at start, swapping reached ~4.0 GB of used swap in every leg (identical in both arms);
page cache carried the 4 GGUF shards + the XXS pack from the previous leg; card2 (iGPU) at 447 MB, unchanged [M];
the passive fault sampler pid 333724 stayed live throughout and was never touched [M].
The engine used card0 only (~5.7-6.9 GiB) — this is the yardstick's layer (one VRAM expert slot, CPU experts),
not the prod mixed tuple; card1 held ~12 MiB [M].

## Deviations and skips

| item | detail |
|---|---|
| D1 args narrowed | the drop list above; identical in both arms, so the parity verdict is unaffected; the effective argv is recorded verbatim in out/CHAMPION.tsv.seg.json (.args) and out/CANDIDATE.tsv.seg.json |
| D2 cwd | /mnt/srcds/Strata for both arms instead of prod's v0215 (all model paths absolute; nothing relative is read) |
| D3 prompt reference dir | the determinism control was written over out/prompt-CHAMPION (the script targets out/prompt-$TAG). The run-1 pcompare line and both cmp sweeps are quoted above from the session log; the surviving directory is run 2. No measurement is lost — the control is stronger with run 2, and both readings are tabulated |
| skipped | compare vs F1G-P1V-1.tsv (the plan's other named ref) — no F1G-P1V-1.tsv.seg.json exists in the tree, so `compare` cannot slice it; the Q8_0 A.tsv comparison is done instead [M file absent] |
| not run | nothing else in G3; G4-G7 are the parent's GPU window |

## Artifacts

| path | what |
|---|---|
| bench/fault-va/out/upstream-ports-g3-20261201/make_g3_configs.py | config generator (base + drop list + arms-identical assert) |
| .../qqG3-CHAMPION.json, qqG3-CANDIDATE.json | the two arm configs (exe-only delta) |
| .../g3_run_arm.sh, g3_prompt_arm.sh, mem_sampler.sh | runners (sha gate, one-engine guard, memory trail) |
| .../out/CHAMPION.tsv, out/CANDIDATE.tsv | the two 4995-row logprob TSVs, sha d6d875bc… both |
| .../out/compare-A-B.json | compare() result, all segments |
| .../out/{CHAMPION,CANDIDATE}.{time.txt,mem.log,run.log}, out/prompt-* | VmHWM, memory rows, stderr/logs, 20 full-vocab logit files per prompt arm |
