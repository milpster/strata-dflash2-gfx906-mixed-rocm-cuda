# The expert-helper binary: can the last unseparated axis be tested cheaply?

**Date:** 2026-11-26 · **Lane:** read-only feasibility recon · **Author:** subagent (Explorer)
**Reproduction status:** **unconfirmed static analysis** (per CONTRIBUTING.md §"Reporting a bug")

Nothing was built, booted, signalled, or GPU-touched. Prod on `:8009` was not read or written. Every
claim below comes from files on disk: the four recorded engine logs, the two source lineages in one git
object database, the recorded binaries and their build trees. One write: this file.

Question: the expert-helper binary (`9d16742d` on arm A, `58c3ae02` on arm B) is the last large variable
that no A/B cell has ever separated. Can it be tested cheaply, or not at all?

---

## 1. Verdict

| question | answer |
|---|---|
| Protocol compatible across the builds? | **Yes, both directions, with no version gate that could refuse them.** Both speak `kProtoVersion = 2` and all eight feature bits; every lane beyond the 24-byte legacy hello ack is opted into per feature bit. |
| Would a swap need a rebuild? | **No.** Both binaries already exist as files on disk. A swap is one path in `port_ab_configs.ARMS[arm]["helper"]` (or the launcher's `P_HELPER`). |
| Does the telemetry show the helpers behaving differently? | **No.** Same fill (6.83 GiB, both stopped by `--fill-mib 7000`), same device free at hello (7569 MiB), **0 timeouts and 0 CPU fallbacks on all four legs**. The only count that differs is the number of rows the *engine* chose to claim. |
| How much of the A-vs-B pair delta could be the helper? | **On the order of a fraction of a percent** — the prompt tier's claims are 0.10 % (A) / 0.14 % (B) of the 69.07 M expert rows a 144k prefill performs, and the arms' own repeat spread is 1.1 % (A) / 4.5 % (B). |
| Cheapest honest test | **A engine + B helper at swap 0, 3 boots (~40 min window)**, giving "does the helper move the leg at all?" A null result eliminates the axis for good. |

The single most useful structural fact: **the helper is constant inside each arm's cross cell.** The
A-native and A-engine+B-server cells both ran helper `9d16742d`; the B cells both ran `58c3ae02`. So the
−26.8 % cross-cell penalty measured on 2026-11-26 is **already helper-free** — the helper cannot
contribute to it by construction. Only the A-vs-B native delta (−4.7 %, smaller than one arm's own
spread) and any future engine claim bundle the helper.

---

## 2. Is the helper protocol version-compatible across the two builds? (§1)

**Yes. There is no field check anywhere that would reject `58c3ae02` talking to the 0.1.57 engine, or
the reverse.** Four independent confirmations:

### 2a. The wire definition is the same file, byte for byte, in both lineages

```
$ diff include/strata/core/expert_helper_protocol.hpp \
       /mnt/srcds/Strata-wt-0218/engine/include/strata/core/expert_helper_protocol.hpp
(empty)   703 lines each
$ diff src/core/expert_helper_socket.cpp   .../engine/src/core/expert_helper_socket.cpp   (empty)
$ diff tools/mixed_gpu/sidecar/helper_main.cpp  .../engine/tools/.../helper_main.cpp     (empty)
$ diff tools/mixed_gpu/sidecar/helper_frame.cpp .../engine/tools/.../helper_frame.cpp    (empty)
```

The engine's client half and the helper's server half are **literally the same sources** on both sides.
The only engine-side file that differs between the lineages is `expert_helper_fallback.cpp` (+4/−0
lines: a `BlobLoanBatch` lease for the managed pool) — that is the CPU fallback path, not the wire.

### 2b. The only hard version rejection on the wire passes on both

`tools/mixed_gpu/sidecar/helper_frame.cpp:197-207` (the helper's frame decoder):

```cpp
if (out.magic != kMagic) return kErrProtocol;
if (out.version != kProtoVersion) return kErrProtocol;
if (out.len > kMaxFramePayload) return kErrProtocol;
```

and `include/strata/core/expert_helper_protocol.hpp:60` in **both** trees:

```cpp
inline constexpr uint32_t kProtoVersion = 2u;   // R2's ABI v2 transport (nt<=8, k10, <=80 entries)
```

Both binaries were built after the last change to that header. The fork header's last commit is
`1ce7ca8261` (2026-11-13); the port tree's copy arrived with its import `5a9a262c24` (2026-11-22).
A's helper is dated 2026-11-21 14:39 (copy in `run/pool-admit-bin`, 23:39 in `run/fsclamp-bin`), B's
helper 2026-11-22 18:57. Both postdate the header in both trees.

### 2c. Every optional lane is negotiated, never assumed

- **Feature word.** `HelloAck::features` (protocol.hpp:211-225). A peer that does not know the field
  answers the 24-byte legacy ack and the client reads `features = 0`
  (`kHelloAckLegacyBytes = 24`, protocol.hpp:225; engine gate at `expert_helper_socket.cpp:405-417`):
  `prompt_rows_`, `prompt_f32_`, `draft_` all come out false and the newer frame types are never sent.
- **Hello flag word with an old-peer retry.** `expert_helper_socket.cpp:364-388`: if the ring flag is
  refused, the client **retries the hello once with the flag clear** — "any helper, old or new, accepts
  flag 0 … No engine/helper version combination is ever left without a working channel."
  (The ring lane is off in both arms anyway: no `STRATA_HELPER_REPLY_RING` in either config's `env`, and
  no "reply ring mapped" line in any of the four logs.)

### 2d. The geometry checks are the same constants on both sides

| check | engine side | helper side |
|---|---|---|
| `max_tok <= kMaxTok(8)`, `k == kK(10)`, `max_entries <= kMaxEntries(80)` | `expert_helper_socket.cpp:409-411` (`kErrGeometry`) | advertises the same constants from the same header (`helper_main.cpp:1911-1913`) |
| hello body/geometry | — | `helper_main.cpp:1896-1906`: unknown `reserved0` bits → `kErrProtocol`; body size vs `claimed_bytes` → `kErrShort`; `n_embd/n_ff/n_layers/n_expert` vs the pack layout, `layer_lo/hi`, `slots>0` → `kErrGeometry` |

All of these describe the **model pack**, not the binary version: 48 layers × 512 experts, n_embd 2560,
n_ff 640, k 10 — identical for both arms (both helpers' logs: "48 layers x 512 experts", warmup
`gu_type=18 d_type=20 n_embd=2560 n_ff=640 L.bytes=2176000`).

**One genuine behavioural difference between the two binaries did surface** — but it is inert here. The
B helper clamps `--reserve-mib 0` to 64 (`expert-helper: --reserve-mib 0 outside 64..4096, clamped to
64`); the A helper does not have that clamp in the binary at all (it prints only "below the recommended
256"). Today's fork source *does* have the clamp (`helper_main.cpp:2150-2158`), so `9d16742d` predates
it — which also means A's helper binary is not byte-reproducible from today's fork tree (§4). Neither
clamp binds: both fills stop at `--fill-mib 7000` first.

---

## 3. What exactly would the leg be? (§2)

### 3a. Who starts the helper

The **launcher**, not the server and not the engine. `serve/server.py:3998-4001`: "The helper process
itself is started BY HAND before the server (the engine never spawns it; absent, the engine warns and
the CPU path serves its rows for the whole run)."

`bench/ab-v0210/rpcprof/port_ab_boot.sh:46-55`:

```sh
env -i "${P_HELPER_ENV[@]}" "${P_HELPER_ARGV[@]}" >>"$P_HLOG" 2>&1 < /dev/null &
helper_pid=$!
... grep -q 'expert-helper: listening on' "$P_HLOG"
```

Helper argv and env are frozen per leg by `port_ab_boot_plan.py:136-137` from
`port_ab_configs.helper_argv()` (`port_ab_configs.py:558-571`) and `helper_env()` (582-587):

| helper argv (both arms today) | helper env |
|---|---|
| `--pack /mnt/srcds/ai/iq3xxs-ud` | `STRATA_HELPER_REPLY_TIMEOUT_MS=600000` |
| `--experts ../Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf` | `PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin` |
| `--device 0` | `HOME=/home/srcds` |
| `--slots 4600` | `TERM=dumb` |
| `--reserve-mib 0` (fill-mib binds first) | |
| `--timeout 63115200000 --begin-timeout 63115200000` | |
| `--socket <sock> --socket2 <sock2>` | |
| `--fill-mib 7000` | |

### 3b. What the engine is told (config keys)

`serve/server.py:3998-4028` `expert_helper_args` maps config → engine argv, and nothing else:

| config key | engine flag | in both W4 configs |
|---|---|---|
| `expert_helper_socket` | `--expert-helper-socket` | `.../run/pa-<KEY>.sock` |
| `expert_helper_socket2` | `--expert-helper-socket2` | `.../run/pa-<KEY>-2.sock` (prompt tier) |
| `expert_helper_slots` | `--expert-helper-slots` | 4600 |
| `expert_helper_timeout` | `--expert-helper-timeout-ms` | 10000 |
| `expert_helper_layers`, `expert_helper_reserve_mib` | optional, **not set** | — |

Runtime lanes are env, not config: `STRATA_PREFILL_HELPER=1` and
`STRATA_PREFILL_HELPER_TIMEOUT_MS=600000` (both in every W4 config `env`).

### 3c. Nothing else pins a binary

```
$ grep -rn "expert_helper_bin|helper_bin|strata-expert-helper" serve/ strata_control/ strata_cli/
(no hits — the server never names a helper binary)
```

The binary path lives in exactly one place: `port_ab_configs.ARMS[arm]["helper"]` (line 41-66) →
`helper_argv()` → generated launcher. The older `tools/mixed_gpu/window_pair.py:285` does the same by
text-replacing a `HELPER="…"` line in the launcher.

**So the leg is:**
1. `ARMS["A"]["helper"] = "run/port0218-nohuge-bin/rpcw-cuda/strata-expert-helper"` (or a `--helper`
   override), engine still `run/fsclamp-bin/rpcw-hip/strata`, server still `v0215`;
2. boot A-native and A-with-B-helper at swap 0 on trial sockets/port (never `:8009`);
3. one `dec144k` leg each (`walls [546.9, 25.4] s` per leg on the recorded W4 cells).

---

## 4. Is the helper build reproducible here? (§3)

| | arm A helper `9d16742d` | arm B helper `58c3ae02` |
|---|---|---|
| binary on disk | `run/fsclamp-bin/rpcw-cuda/strata-expert-helper-patient` (SHA256SUMS) and `run/pool-admit-bin/rpcw-cuda/…` (2026-11-21 14:39) | `run/port0218-nohuge-bin/rpcw-cuda/strata-expert-helper` (SHA256SUMS, 2026-11-24 01:30) |
| size | 52,665,312 B | 55,541,552 B |
| build tree present | **not found** (searched `/mnt/srcds` to depth 5) | **yes**: `/mnt/srcds/Strata-wt-0218/build-cuda-helper` — `CMakeCache.txt` with `STRATA_BUILD_EXPERT_HELPER=ON`, `STRATA_ENABLE_CUDA=ON`, `STRATA_NATIVE_EXPERTS=ON`, `Release`, nvcc at `/usr/local/cuda/bin/nvcc`; `build.ninja`, `compile_commands.json` |
| reproducible from today's tree? | **no, not byte-identically** — the binary lacks the `--reserve-mib` clamp that today's source has (`helper_main.cpp:2150-2158`) | yes (tree + build dir + cache are all here) |

CMake target, both trees: `CMakeLists.txt:1266-1283` `add_executable(strata-expert-helper
tools/mixed_gpu/sidecar/helper_main.cpp tools/mixed_gpu/sidecar/helper_frame.cpp)`, opt-in via
`-DSTRATA_BUILD_EXPERT_HELPER=ON`, **CUDA-only** (`FATAL_ERROR` under `STRATA_HIP_GFX906`), links
`strata_engine strata_kernels_cpu strata_warnings` + the CUDA runtime.

**A swap needs no rebuild in either direction** — both binaries already exist as files. A rebuild would
only be needed to test a *new* helper, and would need the CUDA host (the RTX 3080 box's toolchain is
present, since `build-cuda-helper` links).

What is *not* settled by provenance: the two helpers do **not** have identical device code. Source diff
of the kernels the helper links (port → fork):

| file | difference |
|---|---|
| `src/kernels/cuda/iq_kernels.cu` | 326 diff lines: format-list changes (`X(12)` only in the port), macro refactor (`STRATA_SHARED_ALIGN16(T,…)` vs typed), the port's own `i8_expert.cuh` int8 path, `sm12x_default`/GB10 vs `sm120_default` |
| `src/kernels/cuda/native_moe.cu` | 53 lines: `KU` constant hoisted to `geometry.hpp` in the port, `__fmul_rn` fusion guard added |
| `src/kernels/cuda/native_mmvq.cu` | 18 lines: the port's sm_120/`STRATA_Q80_ROWS1` lane |
| `src/kernels/cuda/quantize_act.cu` | identical |

The model's formats are `gu_type=18`, `d_type=20` (both helper logs' warmup line), which neither side's
diff removes. But "the fmt-18/20 grouped kernels produce the same SASS in both binaries" is **not**
established here — it would need a `cuobjdump`/cubin compare, which this lane did not run. That is
exactly what §6's leg would settle empirically.

---

## 5. How big can the helper's contribution be? (§4, from the recorded logs)

Source: `bench/ab-v0210/rpcprof/out/port-ab-20261123/logs/` (NUL-stripped with `tr -d '\000'`),
same shape both arms: `dec144k`, cold prefill 143,893 tokens, swap 0 on the two W4 cells.

| telemetry line | W4-A-dec-r2 (A) | W4-B-dec-r2 (B) | W2-A-dec-r1 (A) | W2-B-dec-r1 (B) |
|---|---|---|---|---|
| eligible pairs / held by a cache | 15451 / 9125 | 13427 / 11149 | 15451 / 9125 | 13427 / 11149 |
| slots asked | 4600 (9.29 GB) | 4600 (9.21 GB) | 4600 | 4600 |
| **filled slots** | **3655** | **3683** | 3655 | 3683 |
| slot bytes / fill source | 6.83 GiB, `fill-mib` | 6.83 GiB, `fill-mib` | 6.83 GiB | 6.83 GiB |
| device free at hello | 7569 MiB | 7569 MiB | 7490 MiB | 7490 MiB |
| warmup fmt | L16 gu 18 / d 20 | L27 gu 18 / d 20 | — | — |
| window tier reqs / rows | 13466 / 88492 | 10966 / 75880 | 13466 / 88492 | 10935 / 77802 |
| prompt tier reqs / rows | 270 / 68775 | 300 / 96140 | 270 / 68775 | 270 / 69116 |
| **timeouts** | **0** | **0** | **0** | **0** |
| **CPU fallbacks** | **0** | **0** | **0** | **0** |
| socket buffers | snd/rcv 8388608 | 8388608 | 8388608 | 8388608 |

Read-out:

1. **The helper's state is the same in both arms.** Same working set (6.83 GiB, fill-mib-bound on both),
   same device headroom at hello, same socket buffers, same geometry, zero timeouts, zero fallbacks. No
   helper in either arm ever failed a request or handed rows back to the CPU.
2. **The row counts are engine decisions, not helper behaviour.** A's two recorded legs are
   *byte-identical in counts* (13466/88492 and 270/68775 in both W4-A-r2 and W2-A-r1) — the claim pattern
   is deterministic per engine. The A-vs-B difference (B claims 1.4× more prompt rows in W4, but 0.5 %
   more in W2: 68,775 vs 69,116) tracks the engine's own cache state ("held by a cache": 9125 A vs
   11149 B), not any helper choice. The helper is a mirror: it serves what it is asked.
3. **No per-request helper timing exists in either arm's logs.** `STRATA_RPC_PROFILE` is not in either
   config's `env`, so `rpcprofile: claim … reply_us=…` (prefill.cpp:6658-6670) was never emitted, and the
   helper logs carry no timing lines at all. Telemetry therefore **cannot** show a helper speed
   difference; it can only bound the share of work.
4. **The share of work is tiny.** A 144k prefill runs 143,893 × 48 layers × 10 experts = **69.07 M**
   expert rows. The helper's prompt claims are **68,775 rows (0.0996 %)** on A and **96,140 (0.1392 %)**
   on B. Even if one helper computed its rows in zero time and the other in twice the time, the row
   arithmetic would move by ≤0.07 % of the leg.
5. **Latency is the only channel left, and it is bounded by the logs.** `finish_prompt` blocks the layer
   walk (prefill.cpp:6658), so a slow helper is a serial term, not just a throughput term. But 270-300
   claims at 255-320 rows each, all completing inside a 600 s reply deadline with zero timeouts, cannot
   hide a >100 ms-per-claim difference — and 100 ms × 270 claims ≈ 27 s ≈ 5 % of a 547 s prefill. So a
   *large* latency difference is already excluded by "0 timeouts" plus the arms' own 1.1 %/4.5 % spread;
   a *small* one is not measurable from these logs.

**Conclusion for the confound estimate:** the helper is a **plausible explanation for well under 1 %** of
the 144k prefill, and it **cannot explain the −26.8 % cross-cell penalty at all** (constant inside each
arm's cross cell). Against the −4.7 % A-vs-B pair delta, it is one of several sub-percent terms that sit
inside B's own 4.5 % leg spread — not a leading candidate. Reported honestly: that is an argument from
work-share and reliability, not a measurement of helper wall time. Only §6 measures it.

---

## 6. The cheapest honest test (§5)

**Leg: A engine (0.1.57, `4b8251e9`) + B helper (`58c3ae02`), A server tree `v0215`, swap 0.**

| item | value |
|---|---|
| binaries | engine `run/fsclamp-bin/rpcw-hip/strata`; helper **`run/port0218-nohuge-bin/rpcw-cuda/strata-expert-helper`** (already on disk, sha 58c3ae02) |
| what changes vs the recorded A-native leg | one line: `ARMS["A"]["helper"]` (or the launcher's `P_HELPER`). No config key, no argv change, no rebuild |
| boots | **3** at swap 0: A-native r1, A+B-helper r1, A-native r2 — the A-native pair is the control that absorbs session drift (A's own legs span 1.1 %, and this box's legs have drifted up to 4.5 % between boots) |
| cost per boot | ~2-3 min boot + one `dec144k` leg: recorded `walls [546.9 s, 25.4 s]` ≈ 9.6 min of leg |
| total | **~40 min of measurement window, 3 boots, one operator-approved prod-down window** (prod is the gated resource, not the compute) |
| cost avoided | a rebuild (both binaries exist), and a second leg direction (see below) |

**What it would falsify:**
- **Null result (the expected one):** if A+B-helper lands inside the two A-native legs' spread (±1 %),
  the helper is **eliminated as an axis** — it cannot be contributing to the −4.7 % pair delta, and the
  W4 conclusion ("the penalty is a pairing property, not a half") stands with the helper explicitly
  excluded rather than assumed.
- **Positive result:** if A+B-helper moves ≥3 % toward B, the helper carries part of the pairing delta and
  the engine claim must be re-derived with the helper swapped. Even then, one leg per direction is enough
  (the reverse, B engine + A helper, needs the same single-line path change and no build).

**Order of operations (cheapest first):** if the operator will not grant even this, the honest fallback is
**no helper leg at all**, and the report should say "helper unbounded, inferred ≤0.14 % of rows from the
claim counters". A "helper off" arm (`STRATA_PREFILL_HELPER=0`) is *not* a substitute: it changes the
claim pattern and the CPU/GPU split, so it measures the helper's benefit, not the helper binary's
difference.

---

## 7. What this file does not establish

- No boot, no GPU run: every timing statement about the helper is inferred from row counts and from
  "0 timeouts / 0 fallbacks", never measured.
- `cuobjdump`/cubin comparison of the two helpers was not run, so "the fmt-18/20 device kernels are the
  same" is **not** claimed. The kernel sources do differ (§4).
- The 3-boot cost is an estimate from the recorded W4 legs (572 s of leg + 2-3 min boot); no boot was
  timed by this lane today.
