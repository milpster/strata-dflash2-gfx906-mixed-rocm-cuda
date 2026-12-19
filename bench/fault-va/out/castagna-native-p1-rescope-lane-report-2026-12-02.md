# Castagna P1 re-scope onto the native expert path — lane report — 2026-12-02

Branch `fixer/castagna-p1-p5-20261202`. Operator ruling this work follows: "we dont care for ds4, only qwen 3.8
flash next and its variants." CPU + builds only: no kernel launched, no boot, nothing touched `:8009`, nothing pushed.
The first lane's report (`castagna-p1-p5-lane-report-2026-12-02.md`) and its `ds4_iq.cu` code are untouched.

## Verdict in one table

| item | outcome | why |
|---|---|---|
| delta map onto the served kernel | **DONE** — and it changes the plan | the live kernel is the **LDS** layout, not `native_gu_multi_kernel` |
| act-in-smem (delta 1) | **ALREADY PRESENT** — nothing to land | the release LDS kernels already stage the activation rows |
| flat / 1-D item grid (delta 2) | **DOES NOT MAP as written**; the portable half landed as `STRATA_NATIVE_MOE_GRID_STRIDE` | the native kernel has no (tile, group) 2-D item grid to flatten |
| LPR (delta 3a) | **LANDED** — `STRATA_NATIVE_MOE_LPR=1|2` | release hardcodes 2 rows a warp |
| RG (delta 3b) | **LANDED** — `STRATA_NATIVE_MOE_RG=4|8` | release hardcodes 8 warps a block |
| DEDUP (delta 4) | **DOES NOT MAP** — blocked upstream of the kernel | the caller builds one group per (expert, token); dedup is a host/plan change, not this kernel's |
| DEC_KS (delta 5) | **DOES NOT MAP** | the native kernel already splits K over 32 lanes; there is no serial-K variant to split |
| parity guard | **WRITTEN AND BUILT** on HIP gfx906 and CUDA, **not run** | running it launches kernels: the parent's job, on the operator's go |
| gfx906 engine with these changes | **LINKS**, `ldd` exactly as the machine facts require | 0 not-found |

## 1. The delta map

### 1.1 Which kernel the serving tuple actually runs

This is the finding that decides everything else. The first lane's blocker was that `ds4_iq.cu` is not in the prod
binary. The re-scope's premise was that `native_expert_grouped` is, and that is right — but the *inner* kernel is not
the one the plan's port brief assumed.

| evidence | finding |
|---|---|
| `src/kernels/cuda/iq_kernels.cu:5567` | `constexpr int kExpModeDefault = 7;` under `#if defined(STRATA_HIP_GFX906)` — on this card `exp_mode()` returns **7** |
| `iq_kernels.cu:6701-6712` | `em0 == 7` selects `native_gu_lds_kernel<TG, 1, true>` for gate/up |
| `iq_kernels.cu:6795-6802` | `em0d == 7` selects `native_down_lds_kernel<20>` / `<42>` for down |
| `iq_kernels.cu:5900`, `:5995` | those two kernels, `native_gu_lds_kernel` and `native_down_lds_kernel` |
| `launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh` | sets no `STRATA_EXP_MODE`, so the card default 7 stands |
| `/mnt/srcds/ai/iq3xxs-ud/native_experts.txt` | the served pack's layers are `gu_type 22` (IQ2_S) / `18` (IQ3_XXS), `d_type 20` (IQ4_NL) / `42` (Q2_0) |

So the plan's brief, which mapped the deltas onto `native_gu_multi_kernel` ("`src/kernels/cuda/iq_kernels.cu`,
`native_expert_grouped`"), was one level too high. The **LDS** kernel is the target, and it is a different shape:

| property | `native_gu_lds_kernel` (`:5900`) | `native_gu_multi_kernel` (`:1976`) |
|---|---|---|
| grid | `((2 n_ff + 63)/64, cap_groups)` | `((2 n_ff + rows - 1)/rows, gy)` |
| rows a block | 64 (`LDS_RB`, `:5896`), 4 passes of 16 | 8 (one a warp) or 16 |
| rows a warp | **2**, rows `r` and `r + 8` (`:5937`) | 1 |
| activations | **staged in LDS**, `LDS_NT = 4` entries at a time (`:5897`, `:5909`, `:5928-5935`) | global, except the cc-6.0 trellis branch (`:2080`) |
| group stride | **none** — `g = blockIdx.y`, return if `g >= *n_groups` (`:5910-5911`) | `for (g = blockIdx.y; g < ng; g += gridDim.y)` (`:1996`) |
| tokens inside the k loop | **yes** (`TI = true`, `:5944-5970`) | per entry (`:2035-2072`) |

### 1.2 The four techniques, one at a time

| technique | applies? | why |
|---|---|---|
| **1. act-in-smem** | **NO — already present** | the release kernel copies the chunk's `cn` entries' q8_1 rows into `sx_raw` once per block (`:5928-5935`) and the down kernel does the same into `sh_raw` (`:6011-6016`). The first lane's delta 1 (re-read from global per warp) was a real gap in `ds4_iq.cu`; here there is nothing to fix. This is the strongest single result of the re-scope: **the plan's highest-value delta is already the release behaviour on the tuple we serve.** |
| **2. flat (1-D item grid)** | **NO as written; half of it landed** | the flat delta exists because `ds4_iq.cu` had a 2-D `(tile, group)` grid where one axis was pure overhead. The LDS kernel has no such axis: its `blockIdx.x` is already a flat row-block index and `blockIdx.y` is a group. The *other* half of castagna's flat idea — one resident block walking the work instead of one block per item — does map, but as the **group stride** the CUDA layout already has and the LDS layout lacks (`:5910-5911` vs `:1996`). That is what landed as `STRATA_NATIVE_MOE_GRID_STRIDE` + `_GY`, not a re-shaped item grid. Calling it "flat" would be false labelling; the gate is named for what it does. |
| **3a. LPR (rows a warp)** | **YES — landed** | release fixes two rows a warp at `:5937` (`row0`, `row1 = row0 + 8`). `STRATA_NATIVE_MOE_LPR=1|2` makes it a template parameter. |
| **3b. RG (warps a block)** | **YES — landed** | release fixes 8 warps (256 threads, `__launch_bounds__(256)`) with `LDS_RB = 64` rows a block. `STRATA_NATIVE_MOE_RG=4|8` makes it a template parameter, block = `RG*32` threads, still 64 rows a block (`64/(RG*LPR)` passes). |
| **4. DEDUP** | **NO — does not map** | dedup removes *duplicate experts within a window*. The kernel receives `grp_ptr[]` and `grp_start[]` already built; a duplicate is two entries pointing at the same blob. Collapsing them is a **caller/plan** change (`src/core/verify.cpp:2373` builds `pl`, `:2403` calls the kernel), and the kernel cannot do it without rewriting `ent_dst`/output routing. Out of this lane's kernel scope, and it would not be bitwise-preserving of the group structure. |
| **5. DEC_KS** | **NO — does not map** | `DEC_KS` in castagna splits the K dimension across warps for the small-token case. The native kernel already spreads K over all 32 lanes of a warp (`:5948`: `for (k = lane; k < nb*ipb; k += 32)`) and reduces with `warp_sum` (`:863`), five xor-shuffles over 32 lanes. There is no serial-K loop left to split; adding warp-level K splitting would change the reduction tree and break bitwise parity for no structural gain. |

### 1.3 What the native structure offers that `ds4_iq.cu` did not

| opportunity | status |
|---|---|
| a **group stride** so a call with few groups stops launching `cap_groups` block rows that return immediately | **landed** (`STRATA_NATIVE_MOE_GRID_STRIDE`, `_GY`). This is the real cost the LDS path pays and the CUDA path does not: `verify.cpp:2414` passes `gy = 0` meaning "cap", and on gfx906 that argument is dead because the LDS launcher ignores it: the gate/up launch takes `cap_groups` unconditionally (`:6699`), and so does the down launch (`:6792`). |
| LPR/RG retuning for the LDS layout's 64-row block | **landed** (the tunables). |
| the existing **SwiGLU + q8_1 fusion** (`STRATA_HIP_SWIGLU_FUSED`) and **EXPDEC** (`STRATA_EXPDEC`) | **already present**, and they are the better-value knobs on this card — the A/B arms include them as context, not as this lane's work. |

## 2. The landed gates

`src/kernels/cuda/iq_kernels.cu`, one block at `:6060` (`namespace nme`), built only with
`-DSTRATA_NATIVE_MOE_EXP=ON` (`CMakeLists.txt`, new option next to `STRATA_DS4_MOE_EXP`, **OFF**).

| gate | values | default | effect |
|---|---|---|---|
| `STRATA_NATIVE_MOE_LPR` | 1, 2 | unset = 0 = release | rows a warp |
| `STRATA_NATIVE_MOE_RG` | 4, 8 | unset = 0 = release | warps a block |
| `STRATA_NATIVE_MOE_GRID_STRIDE` | 0, 1 | unset = 0 = release | a block row strides over groups instead of taking one |
| `STRATA_NATIVE_MOE_GY` | 0..cap | unset = 0 = cap | the group rows the stride uses (only with the stride) |

Each gate is independent; an unset gate takes the release's own value, and an invalid value is zeroed so an A/B cannot
read a silently dropped gate as a measured zero. The launchers `nme::launch_gu` / `nme::launch_down` return `false`
when **every** gate is unset, and the release `switch` runs — so the default path is unchanged **by construction**,
not by measurement. `em0 >= 6` is required at the dispatch site (`:6705`): mode 5 uses `DotG<TG,0>` (the byte-SIMD
sign path gfx906 lacks), whose integers are not this kernel's, so the gate refuses below mode 6.

`native_moe_set` / `native_moe_clear` / `native_moe_armed` are declared in
`include/strata/kernels/iq_kernels.hpp` for the bench and the guard. `native_moe_armed()` exists so the guard cannot
silently compare the release kernel against itself.

### 2.1 Why every landed delta is claimed bitwise

The release gives a warp rows `(r, r+8)` of a 16-row pass; the gated kernel gives it `LPR` consecutive rows. The
group stride moves a group from `gridDim.y` to a loop. **None of that enters a sum**: each (row, entry) sum keeps the
release's k range (`k = lane; k += 32`), its lane mapping, its `DotG<TG,1>` integer dot, and its five xor-shuffle
`warp_sum` butterfly over 32 lanes; which warp computes a row is not an operand. So the contract is **bitwise**, not 1e-4 — this is
the same arithmetic on a different grid, not a re-associated reduction. That is a stronger claim than the first lane
could make for its LPR/RG (it bounded those at 1e-4 because `ds4_iq.cu`'s lanes a row did change).

## 3. The parity guard

`src/kernels/native_moe_decode_parity.cpp`, a sibling of `iq_moe_decode_parity.cpp` on the `native_grouped_parity`
pattern. CMake target `native_moe_decode_parity`, registered as a ctest only when `STRATA_NATIVE_MOE_EXP=ON`.

| property | how |
|---|---|
| same Args to both paths | one `native_expert_grouped` call per arm; the gates are set with `native_moe_set` and the release run has every gate unset |
| what is compared | the scratch's **gate, up, h, hq** and the **out** tensor, `memcmp` per float, plus `hq` bytes |
| contract | **bitwise on every buffer** (see 2.1); no 1e-4 arm — a delta that cannot hold bitwise here is a defect |
| layout forced | `native_expert_set_mode(7, 0)` — the deltas *are* the LDS layout, so a CUDA card (default mode 0) would otherwise compare two kernels neither of which is the delta |
| geometry | n_embd 2560, n_ff 640 (the served pack) with IQ2_S/IQ3_XXS gate-up against IQ4_NL/Q2_0 down; plus IQ3_S and IQ4_XS |
| group shapes | 24×1 (decode), 12×4 (a full `LDS_NT` chunk), mixed `{1,2,3,4,1,3,2,4,1}` (short chunks) |
| arms per shape | lpr=1, lpr=2, rg=4, rg=8, grid_stride, grid_stride gy=1, gy=2, lpr1+rg4+stride, lpr2+rg8+stride, all-on |
| skip behaviour | a build without the option, or a run with no gate armed, **skips and says so** |

**It has not been run.** Running it launches kernels, which is GPU work the operator's occupancy forbids and the
parent's to schedule. Build evidence only, below.

## 4. Builds

Every command CPU-only. Fresh, descriptively named build dirs; no existing build dir touched.

| # | command | exit | what it establishes |
|---|---|---|---|
| 1 | `cmake -S . -B build-cast-native-906 -G Ninja -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0 -DSTRATA_NATIVE_MOE_EXP=ON` (with `CC/CXX=gcc-15`, header overlay, `--gcc-install-dir`) | **0** | the machine-facts gfx906 configure, **with a native-path target in it** (unlike the dsv41 lane, whose target gfx906 excludes) |
| 2 | `ninja -C build-cast-native-906 native_moe_decode_parity` | **0** | the guard compiles and links on **HIP gfx906** |
| 3 | `ninja -C build-cast-native-906 strata` | **0** | **the engine links** with these changes on gfx906 |
| 4 | `cmake -S . -B build-cast-native-cuda -G Ninja -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_MOE_EXP=ON` | **0** | CUDA configure |
| 5 | `ninja -C build-cast-native-cuda native_moe_decode_parity` | **0** | the guard compiles and links on **CUDA** |

### 4.1 ldd — the machine-facts check, passed

`LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib ldd build-cast-native-906/strata`:

| library | resolves to | expected |
|---|---|---|
| `libhipblas.so.2` | `/opt/rocm-6.1.0/lib/libhipblas.so.2` | yes |
| `libamdhip64.so.6` | `/opt/rocm-6.1.0/lib/libamdhip64.so.6` | yes |
| `librocblas.so.4` | `/home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4` | yes |
| not found | **0** | yes |

This is the first time in this campaign a branch has an `ldd` at all: the dsv41 lane could not link an engine on
gfx906 because its target is excluded there. The kernels are in the binary: `nm -C build-cast-native-906/strata |
grep -c 'native_moe_gu_lds_kernel\|native_moe_down_lds_kernel'` = **48**; `native_moe_armed` = 1.

### 4.2 Build-environment quirks carried (and one corrected)

| quirk | status |
|---|---|
| ROCm 6.1.0's clang 17 cannot parse GCC 16 libstdc++ | **carried**: `CC/CXX=gcc-15` + `--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15` |
| `/usr/include/hip` is HIP 7.1 and wins over 6.1.0 | **carried**: a copy of `/opt/rocm-6.1.0/include/hip` passed first as `-I` (`/tmp/opencode/hip610-overlay`) |
| the golden pin `/usr/bin/c++` = GCC 16 is drift since 11-06 | **corrected in observation**: on this box `/usr/bin/c++ --version` is now **GCC 15.2.0**. The first lane's "GCC 16" no longer reproduces; the explicit `gcc-15` pin is still what the build uses, so the workaround is unchanged and the drift is now the other way |

## 5. The A/B window definition

Champion tuple per `CHAMPION.json` (engine `run/candidate-pin-20261201-upstream-ports/rpcw-hip/strata`,
sha256 `6e2b48f45d26fa20…`, helper `…rpcw-cuda/strata-expert-helper` sha256 `9d16742d5f30e9c1…`, pack
`/mnt/srcds/ai/iq3xxs-ud`, 38 GiB pool). Each arm is the champion + one delta, **rebuilt from this branch with
`-DSTRATA_NATIVE_MOE_EXP=ON`** (all arms share that build; only the env differs, so the binary is constant).

The arm-rebuild command must carry the **machine-facts serving pair** for the DFlash runtime this box serves with, or
the A/B engine is not the champion's runtime:

```sh
PATH=/opt/rocm-6.1.0/bin:$PATH CC=/usr/bin/gcc-15 CXX=/usr/bin/g++-15 \
cmake -S . -B build-cast-native-906-ab -G Ninja \
  -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0 \
  -DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF \
  -DSTRATA_NATIVE_MOE_EXP=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_FLAGS="-I/tmp/opencode/hip610-overlay --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -Xcompiler -fPIC"
```

Note the DFlash pair: the §4 link-proof build carried `STRATA_ENABLE_DFLASH2=OFF` / `STRATA_HAVE_DFLASH2=ON`, which is
fine for proving the link but is **not** the serving tuple — an A/B engine must be built `ON`/`OFF` (the machine facts'
serve/layer-split DFlash runtime) so the arms measure the champion's runtime and not a different one.

**Precondition, not a step to skip: the parity guard must run on a card and PASS before any leg.** The parent runs it
on the operator's go; until then no arm below may be measured.

| arm | `STRATA_NATIVE_MOE_*` | what it tests |
|---|---|---|
| **A0 baseline** | *(none — the release LDS kernels)* | the control; must be the same build with every gate unset |
| **A1** | `LPR=1` | one row a warp: twice the warps' rows, half the rows' reuse per warp |
| **A2** | `RG=4` | 4 warps (128 threads), so a block still covers 64 rows in 8 passes of 8 rows instead of the release's 4 passes of 16 (`NPASS = 64 / (RG * LPR)`) |
| **A3** | `GRID_STRIDE=1` | the group stride: kills the empty block rows a low-group call launches |
| **A4** | `GRID_STRIDE=1 GY=8` | the stride with an 8-row group grid |
| **A5** | `LPR=1 RG=4 GRID_STRIDE=1 GY=8` | **all-on** |
| **A6 context** | `STRATA_HIP_SWIGLU_FUSED=1` | not this lane's work: the already-present fusion, to show what the LDS path's other knob is worth on the same day |

Protocol: n≥3 same-day legs per arm, interleaved with A0 (the campaign's paired form), memory tracked per leg
(`max_rss_mib`, `min_avail_mib`, `max_swap_used_mib`, per-card `max_vram_mib`), the sha-guarded ledger arbitrating.

**Keep rule (the castagna plan's, unchanged): ≥ +2.0% TG with the greedy sha identical.** Revert on any fault class
or a sha divergence. A gate below +1% on its own is dropped rather than carried.

Expected shape, stated as a forecast and not a result: A3/A4 are the only arms that remove *work* (empty blocks); A1/A2
only re-partition it, and on a bandwidth-bound decode they are as likely to be flat or negative. A0 vs A6 is the
honest yardstick for whether geometry tuning matters at all next to the fusion already available.

## 6. What does not apply, and why — summary

| plan item | verdict |
|---|---|
| act-in-smem | **already the release behaviour** on this path (`:5928-5935`, `:6011-6016`) |
| flat 1-D item grid | **no 2-D item grid exists** in the LDS kernel; the portable half is the group stride, landed under an honest name |
| LPR, RG | **landed** |
| DEDUP | **not a kernel change**: groups are built by the caller (`verify.cpp:2373`), collapsing duplicates rewrites output routing |
| DEC_KS | **no serial-K loop to split**: K is already over 32 lanes, reduced by `warp_sum`'s five xor-shuffles |

## 7. Limits of this report

Static and build evidence only. No kernel was executed, no parity arm was run, no leg was measured, and the +2.0% keep
rule is untested. The bitwise contracts in §2.1 are argued from the code and **not yet observed** — the guard exists
precisely so the parent can settle that on a card. The champion sha256s are quoted from `CHAMPION.json`; this lane did
not re-hash the pinned binaries.

## 8. Provenance

Oracle round 16 returned **SOUND / APPROVED**: the reframe (the LDS layout, not `native_gu_multi_kernel`, is the kernel
the serving tuple runs) verified as the load-bearing finding, and the delta map, the bitwise-parity claim, the builds
and `ldd`, and the A/B arm table all verified. Round 16 raised five NICEs, folded by this commit:

| NICE | fold |
|---|---|
| line-cite drift | `:5906` → `:5910-5911`; `:1998` → `:1996`; the parent-file `:6413` → the real `cap_groups` sites `:6699` (gate/up) and `:6792` (down) |
| A2 arm prose | `RG=4`/`LPR=2` is 8 passes of 8 rows a block, not "4 of 16" (`NPASS = 64 / (RG * LPR)`) |
| guard header | the unrun FF 512 / Qwen3.6 second shape dropped from the comment; the guard covers the served shape only |
| butterfly wording | `warp_sum` is five xor-shuffles over 32 lanes, not a "32-step"/"16-step" butterfly |
| DFlash pair | §5's arm-rebuild command now carries the serving `STRATA_ENABLE_DFLASH2=ON` / `STRATA_HAVE_DFLASH2=OFF`; the §4 link proof's `OFF`/`ON` is noted as link-only |

A stale `:5946` in the DEC_KS sentence (the k loop is at `:5948`) was corrected with the butterfly wording. No
measurement, no kernel run and no build is added by this commit; the §4 evidence is unchanged.
