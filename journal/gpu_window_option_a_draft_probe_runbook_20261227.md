# GPU window runbook: two-card Option A draft probe (DFlash2 draft-only probe), rewritten 2026-12-27

Status: PREPARED, NOT RUN. `No window is open and no leg has run.` The one GPU-touching event on record is an accidental
engine boot that never loaded a model; it is written up in section 9.1 rather than glossed over. A window opens only on
an operator go, and `not while Glimmer holds the cards` (section 2.1: lock glimmer-window-exp1 until about 01:12 on
2026-12-28).
Repo /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD a78d7751dd.
Scripts: journal/start_dflash2_probe_window_20261227.sh, journal/stop_dflash2_probe_window_20261227.sh.
Source of the plan: Oracle ruling ses_d47a2dd3bffeMM8d9NRzgw0wDr (benchmark shape, ports, CPU set), Operators
2026-12-27 decisions recorded in brainfile.txt (both Radeon cards, experts in host RAM, no NVIDIA helper).
Revision R11 at 2026-12-27 local: `the quality leg's reference arm is decided — the same Q4 pack against itself with
--same-config, determinism only, no G4 bars, no download` (section 8.1), with the reference manifest recorded (8.2) and
`the gate runner and its tests APPROVED at 978 / 1074 lines` (section 8, both shas re-hashed on disk). `R6 to R10 are
superseded and their line counts are stale.` The recorded Oracle verdict on the final engine bytes stands: APPROVED
(ses_d46cab969ffeUyLd28cWzF0RRU), R4 and R5 fixes approved, the other 15 files approved with identical shas, no blockers,
no required fixes.

`One accidental engine boot happened and is recorded in full in section 9.1`: pid 880110, port 8010, about 315 B of log,
no model load, no GPU allocation, stopped by the stop script, both Radeons back at 10 MiB and Qwen4 answering 200.

`This replaces the earlier 203-line version, which said the 52 GiB single-GPU requirement was a hardware blocker.
That was wrong: it was a wiring gate. Section 4 now describes the opt-in that lifts it.`

## 1 Authority and gates

1. Operator go is required before ANY GPU action: no boot, no probe, no benchmark leg, no quality leg.
2. `Production promotion is forbidden in this window.` The window records findings and measurements. The operator
   decides every promotion. Nothing here changes a prod config, a prod binary or a prod default.
3. The window owner never runs /mnt/srcds/Strata/stop-prod.sh or /mnt/srcds/Strata/stop-all.sh. Both pgrep-match
   live Qwen4 and would kill it: stop-prod.sh:19 sweeps `strata --serve`, and stop-all.sh:33 sweeps
   `strata --serve` and `serve/server[.]py --engine strata`. Qwen4 prod is `serve.server` plus `strata --serve`
   (measured running, section 2), so either script is a live hazard. Start and stop go through this runbook's own
   scripts, which act on one recorded pid only.
4. Whoever starts the window finishes it: probe, teardown, verification, close-out, on success and on failure.
5. Rule 43/44: only Swift 1.5 UD IQ3_XXS runs on prod, and it lives on local prod, so prod down means local agents
   time out. This window does not stop prod at all (section 2), so the risk is a neighbour, not an outage.
6. Rule 24: this runbook and every report from it go to Oracle for review before follow-up work.

### 1.1 Port waiver, the AGENTS.md 8009 rule does not apply inside this window

AGENTS.md says the engine always serves on 8009. Qwen4 prod now holds 8009, so that rule is waived here. Recorded
layout, operator-approved:

| Port | Owner | Rule for this window |
|---|---|---|
| 8009 | Qwen4 prod (GSQ RCO Q4_K_S on the RTX 3080) | `never touch`, never bind, never stop |
| 8010 | NemoChonk probe and benchmark | the only port this window uses |
| 8101 | Qwen4 benchmark | `do not use` |
| 8019 | retired | not used, not revived |

Re-measured 2026-12-27 late, after the host reboot: 8009 listening and healthy, 8010 free, 8101 free.

### 1.2 Window lock

`The lock is live and held by Glimmer right now.` Read verbatim on 2026-12-27 late:

    owner=glimmer-window-exp1
    window_id=20261227-glimmer-exp1
    created=2026-12-27T21:12:09+01:00
    window_end=2026-12-28T01:12:09+01:00
    p2p_active=1

Earlier notes quoted a stale entry (glimmer-window-gate1, ended 2026-12-26) and must not be relied on; that file has
been rewritten since. `While this entry is in the future, Glimmer owns both Radeons`, so our window waits for their
release at about 01:12 or for an explicit Glimmer message plus an operator go. Treat the live process check the same
way: it decides too.

At window open the owner overwrites it with four facts, keeps the file readable and keeps the `p2p_active` field the
current Glimmer entry carries, since the probe uses both cards:

    owner=nemochonk-window-owner
    window_id=<yyyymmdd>-nemochonk-optiona-<n>
    created=<ISO 8601>
    window_end=<ISO 8601>
    p2p_active=1

Then the owner announces `window_id` to both neighbour lanes and gets an answer:

- Glimmer lane ses_d580506bbffeFBaoX96E1u7JEp: confirm no engine of theirs is running and none will start inside
  the window_end, since they use both Radeon cards.
- Qwen4 lane ses_d52ddaec5ffeyPsu0SzOGtveuy: confirm they have no 8009 stop/restore and no 8101 benchmark planned
  inside the window_end.

Until both answers arrive the window does not open. On close the owner announces released and restores the lock
file to a plain "free" state.

## 2 Coexistence with Qwen4 prod (constraints from the Qwen4 lane, 2026-12-27)

Qwen4 prod stays up for the whole window. Measured facts it imposes:

| Fact | Value | Why it constrains us |
|---|---|---|
| Listener | 127.0.0.1:8009, python `serve.server` (pid changes per restart, originally 273320), taskset 8-15 | 8009 is theirs |
| Engine | `strata --serve` (originally pid 273861), RTX 3080 as its gpu 0 | `anything touching CUDA device 0 is forbidden` |
| 3080 memory | 7242 of 8192 MiB used | the card is nearly full, it is not a candidate |
| Its own limit | `--memory-limit-mib 34816`, VmHWM about 23.7 GiB | host RAM is shared, not free |
| CPU | both pids on logical 8-15, the engine alone on cpu 8 | we take 0-7 only, never pin 8-15 |

`These pids change on every Qwen4 restart, so nothing here reads them from this table.` Re-measured the same day
after a restart: listener pid 3792292 (taskset 8-15) and engine pid 3792605 (taskset 8), engine VmHWM 24849368 kB
= 23.7 GiB, matching the dispatched figure, and nvidia-smi showed 7182 of 8192 MiB used on the 3080. The preflight
below therefore checks the port and the health, which survive a restart, and not a pid.

Rules that follow, all mandatory:

1. `taskset -c 0-7` and `--cpu-threads 7`. Never pin 8-15. `One value is fixed and recorded: 7.` Note the trap:
   auto thread selection is `cpu count in the affinity mask minus 3` (nc_cpu_mxfp4.cpp:595-601), so an 8-CPU mask
   would pick 5, not 7. We pass 7 explicitly so the number cannot drift with the mask, and the record states 7.
2. Host RAM is a shared budget. Keep total used below about 50 GiB with at least 10 GiB available, and never rely on
   swap for experts. `Abort before boot if MemAvailable < 8 GiB.` The start script refuses at that threshold; when the
   gate passes it writes the reading into the preflight record (section 9 says what a refusal leaves behind).
3. Do not touch the /mnt/srcds/Strata-wt-qwen4-* worktrees, the run/qwen4-3080-prod config, or ports 8009 and 8101.
4. Notify the Qwen4 lane of the intended start time and duration, and expect the same back. NemoChonk pins a large
   host pool (about 22 GiB), so their 32-minute benchmark windows and ours must not overlap. `Overlap is not
   attempted: one owner of the cards at a time.`
5. Before boot and after stop: Qwen4 must be healthy on 8009 `and` answer one real completion with HTTP 200 and
   non-empty text. Health alone is not proof, per the Qwen4 lane.

NemoChonk's routed experts live in host RAM for this deployment, so the host is the scarce resource. The engine
reports what it took as `Host RAM experts: <n> GiB` on stderr at load (nc_engine.cu:5556); that line is copied
into the record as `expert_ram_gib`, never assumed.

### 2.1 Neighbour status on 2026-12-27 late, and what decides our window

Recorded because it decides when our window may open. The Qwen4 and lock facts come from the neighbour lanes and from
the lock file; they are not our measurements.

| Neighbour | State |
|---|---|
| Qwen4 prod 8009 | `up since 21:11` after a host reboot; health ok, model qwen4-35b-a3b-gsq-rco-q4_k_s (re-checked by us) |
| Qwen4 bprime diagnostic window | `on hold`, no start time; when it runs it stops 8009 with a heads-up and a restore notice |
| Glimmer | `holds both Radeons` under lock glimmer-window-exp1, 21:12 to 01:12, with timed 145k legs about 22:00 to 00:10 |

What follows for this runbook:

- `The NemoChonk window cannot open before Glimmer clears.` Either they release at about 01:12 and we take the cards
  then, or an earlier operator go plus an explicit Glimmer message frees them sooner. Silence is not a clear.
- Our lock entry overwrites theirs with `owner=nemochonk-window-owner` at window open, so the four-field write in
  section 1.2 still applies; it must not be written before Glimmer confirms.
- If the Qwen4 bprime window overlaps our own, 8009 goes down on purpose. Our Qwen4 health preflight (section 9) will
  then refuse, and `that refusal is correct, not a fault`; wait for their restore notice and re-run the preflight.
- `Avoid host RAM pools above about 20 GiB while bprime runs.` Their diagnostic runs alongside; a NemoChonk boot with a
  bigger pinned pool would compete for the same host pages.
- Their host builds on CPUs 0-7 are allowed and may share our cpuset. Expect their compile threads as a speed
  confound in any leg that overlaps a build; a clean benchmark leg waits for a quiet 0-7 mask.

## 3 Step 0 before the probe: mapped alias diagnostic

Still the first GPU action in the window, unchanged in purpose. It is a separate binary, built offline, never run:
out/final_offline_verify_20261224/mapped_alias_build/hip_mapped_alias, 115256 B, sha256
bb8920bab8f5b21277ebf8e0a9ab5d00c36ae1b61a8568dbcf2ba18705b35a53 (hashed today; the older notes carried only the
size). Run:

    LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib \
    HSA_OVERRIDE_GFX_VERSION=9.0.6 \
    out/final_offline_verify_20261224/mapped_alias_build/hip_mapped_alias

- Alias is a distinct device address and the copy-back path is reachable: proceed.
- Alias equals the host pointer: record host_mapped_alias and end the window without starting the probe. There is no
  flush path, so the copy-engine route cannot publish.
- coherent_established=false is expected and is a note, not a blocker. Exit 77 means no HIP device was visible: a
  setup fault, not a result.

`This is a different blocker from the GPU count.` The seq/probs mapping path refuses host_mapped_alias outright
(nc_dflash2_draft_probe_wiring.hpp:106-175: mixed or identical host/device pairs fail closed), and a two-card capture
does not change that. Two cards fix VRAM, not pointer mapping.

## 4 Two-card probe support, the opt-in that replaces the 52 GiB blocker

`STATUS: APPROVED. The two-GPU opt-in is implemented, built offline on the final bytes, and a recorded Oracle verdict
now covers those exact bytes. It is NOT yet GPU-run; the first run is this window.`

Measured with `git status` at this revision: `17 modified engine files plus 1 untracked`
(engine/src/nemochonk/hip/nc_tf_probe.cu), 18 entries in all. A dispatch note said 16; `the disk count of 17 is the one
to quote`. Source shas for the audit trail, all re-hashed on disk now:

| Source | Lines | sha256 |
|---|---|---|
| engine/src/nemochonk/nc_engine.cu | 6518 | `c5ff3dcd8a9dbcf0d796686d738fc128157e9c5d3d68715cd2b66061373a77a3` |
| engine/src/nemochonk/nc_main.cpp | 1376 | `fcf68e6ccd9b4002d24d970f95e9a22c618a6be46ef062502b5b3ae3c5ea97e6` |
| engine/src/nemochonk/hip/nc_tf_probe.cu | 277 | `a28101172444c7776235edacc0be2957bcdc328c35fb9920c41383c5cf763d81` |

The old text said the probe needs about 52 GiB of free VRAM on ONE card and must refuse on this box. That was a scope
and wiring gate, in three parts, and all three are addressed by an opt-in flag:

| Part | Before | With `--dflash2-multi-gpu` |
|---|---|---|
| Tap load gate | `n_gpus != 1` refused (nc_dflash2_taps.hpp:162) | `n_gpus == 2` allowed, `--peer-device` still refused, 3+ refused |
| Where taps land | ring per card, head read from the wrong card | one ring on the head GPU (last `--gpu-ids` card), the other card's taps copied into it by cross-device copy |
| VRAM estimate | every tensor counted, first card only | routed-expert tensors (`_exps`) left out, free VRAM summed over both cards |

Citations, all re-measured on the current bytes: the multi-GPU gate nc_dflash2_taps.hpp:159-174 (the `n_gpus` rule at
:162, peer refusal :168-172); the estimate helpers nc_dflash2_weights.hpp:183-214 (`nc_dflash2_host_expert_tensor_name`
at :183, `nc_dflash2_estimate_model_bytes` at :201, `nc_dflash2_estimate_avail_bytes` at :214); the engine side calls
the gate at nc_engine.cu:4440 and the flag check helper at :4447, and the free-VRAM refusal prints at :4645-4648. The
flag is `default false` (nc_engine.hpp:80-87), so `the flag-off path stays byte-identical` to the approved build; a run
without the flag answers exactly what it answered before, and the CLI refuses the flag when the capture is off
(nc_tensorfold_cli.hpp:117-127, nc_main.cpp:986-989, exit 2).

`How far the review reaches, stated exactly, with the verdict now recorded:`

| Gate | State on the final bytes `c5ff3dcd` |
|---|---|
| Implementation | `implemented` in the working tree (17 modified files + 1 untracked) |
| Oracle review, final bytes | `CLOSED, APPROVED` (Oracle ses_d46cab969ffeUyLd28cWzF0RRU): R4 and R5 fixes approved, the other 15 files approved with identical shas, the engine change set approved for this window — no blockers, no required fixes |
| Change set covered | nc_engine.cu `c5ff3dcd` (6518 lines), nc_main.cpp `fcf68e6c` (1376 lines), 16 files together |
| Build ordering | binaries `08b96643` / `eba853d3` / `42e44e72` were built `after` the final source mtimes, so they carry the approved source, not an earlier copy |
| Earlier rounds | the pre-R4/R5 independent audit and the first Oracle verdict (brainfile:8974) covered a six-file diff; `this verdict supersedes both for these bytes` |
| Device-free checks | ldd, `--help`, strings and the zero-/dev/kfd probe, on the final standalone bytes |
| GPU run | `not done`; the first two-card boot is this window |

`Approval is not a prediction that the boot will work.` These risks are runtime-only and stay open until the window
measures them; none is a code defect the review could have closed:

| Residual risk, runtime only | Why the review cannot settle it |
|---|---|
| Two-card tap copy on gfx906 | the cross-device copy path is reviewed, but no run has moved taps between two Radeon VIIs |
| Peer access | whether the pair exposes peer access decides D2D versus host staging; unknown until the boot prints it |
| Per-slot stalls | expert slots are smaller with host-resident experts, so per-slot stalls may cost decode speed; a performance question, not correctness |
| VRAM estimate per-card placement | if the estimate is optimistic the load `fails closed at the device allocation`, which is the intended outcome, then the boot is a diagnosis |
| tf.bin runtime layout | the writer and the comparator agree on paper only; one GPU run must produce a file the comparator reads |
| home_cpus_test mask artifact | a mask-dependent test artifact, not engine behaviour; must not be read as a window fault |

`A verdict is a statement about the code, and the window is where the code meets the cards.` The table above is what the
window still has to answer.

`Fresh gfx906 binaries, FINAL, in out/window_binaries_20261227/` (kept as the window's build directory, both routes
from the same source):

| Route | File | Size (B) | sha256 |
|---|---|---|---|
| standalone (the one we boot) | out/window_binaries_20261227/standalone_gfx906_build/strata-nemochonk | 4,696,664 | `08b9664397aba7c8a7b77cc7cf2ceb831007f8670b7c13e73077d963b133b4f0` |
| hip | out/window_binaries_20261227/hip_gfx906_build/strata-nemochonk-pr | 4,611,544 | `eba853d31584b63423c74b0d1d1510c0e0a43122224f1efeaa2fa8812b64d5e7` |
| hip route probe | out/window_binaries_20261227/hip_gfx906_build/nc_tf_probe | 4,385,904 | `42e44e729f0b151b84ea250bcd4f0bc039ce6c03df82ac6b414dd2b0b1d1e44c` |

`The third file in that hip directory, strata-nemochonk, 16,976,272 B sha 7280228e..., is the ncx runtime and NOT an
engine. Never launch it for the probe.`

Proven on the final standalone bytes by the build lane and re-hashed here: `--dflash2-multi-gpu` appears 5 times in
the strings, `--dflash2-draft-probe` is present, the `--elastic` strings are present, `--help` exits 0, `ldd` under the
production library path is correct, and `--help` opens no /dev/kfd. That last one matters: it means the offline checks
touched no device. The earlier binary that carried no `dflash2-multi-gpu` string at all is why this matters — against
it the flag exited 2 with `Unknown argument` (nc_main.cpp:947), which is loud but is not a result.

Expected new-binary effect on this box: the estimate leaves the expert tensors to host RAM and counts both cards
(after each card's reserve), so the need figure becomes the dense plus KV plus draft slab plus tap ring instead of
model-plus-everything. If the gate still refuses, it refuses with
`insufficient free VRAM for target plus DFlash2 draft slab and tap capture: free=<n> need=<n>` and exit 1. That
message is the signal to record free and need and stop, not to add flags.

Model footprint, measured with stat on disk: /mnt/srcds/ai/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL holds shard 1
= 49,524,185,280 B (`46.12 GiB`), shard 2 = 3,858,659,584 B (`3.59 GiB`) and mmproj-F16 = 3,339,516,384 B (`3.11 GiB`),
about 53 GiB in all; the DFlash2 directory adds about 1.8 GiB. `Sizes here are GiB (1 GiB = 2^30 B)`, and no figure is
quoted in MiB, so nothing has to be converted twice. The shards do not change: experts are host-resident, dense and KV
go in VRAM.

## 5 Launch configuration, probe leg

Binary: `the window boots the fresh standalone build.` FINAL, hashed on disk:

    out/window_binaries_20261227/standalone_gfx906_build/strata-nemochonk
    4696664 bytes, sha256 08b9664397aba7c8a7b77cc7cf2ceb831007f8670b7c13e73077d963b133b4f0

`This is now the script's default BIN`, so no override is needed, and `the probe count must be passed explicitly`:

    NC_NPROBE=1 journal/start_dflash2_probe_window_20261227.sh

The preflight file records the path, the sha and the probe count the boot actually used. The hip route engine in the
same build directory is `strata-nemochonk-pr`, 4,611,544 B, sha256
eba853d31584b63423c74b0d1d1510c0e0a43122224f1efeaa2fa8812b64d5e7; it is the other route, not the one this runbook
boots.

Old binary, kept only so nobody mistakes it for the new one:
out/final_offline_verify_20261224/standalone_gfx906_link_build/strata-nemochonk, sha256
739fab3f855ed1cd27dd99d09d14b99c5f4bd56bd7c17f9bf63f7b0c8a9e66e2. `It has no --dflash2-multi-gpu and must not be
used for the probe leg.`

The naming trap, unchanged and now proven in the new tree too: in out/window_binaries_20261227/hip_gfx906_build,
`strata-nemochonk` is the ncx runtime (16,976,272 B, sha 7280228e...) and `strata-nemochonk-pr` is the engine. Never
launch by name guess; check the path and the sha.

Flags for the probe boot:

    --model /mnt/srcds/ai/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL
    --tensorfold-weights /mnt/srcds/ai/NemoChonk-Nano-95B-A7B-DFlash2
    --gpus 2 --gpu-ids 0,1
    --dflash2-multi-gpu
    --dflash2-draft-probe 1
    --port 8010 --host 127.0.0.1
    --ctx 4096
    --cpu-threads 7
    --vram-experts-gb <value>  --vram-reserve-gb <value>
    --promote 3

`--tensorfold-weights must point at /mnt/srcds/ai/NemoChonk-Nano-95B-A7B-DFlash2.` Do not use
/mnt/srcds/dflash2/checkpoint, which is a different tree. The probe count is 1 here: the contract is one request per
boot (section 6), so a large N buys nothing and only widens the chunk requirement.

`<value> placeholders are fixed by the owner at boot, from the preflight numbers, and recorded.` Guidance, not a
guess: `--vram-reserve-gb` default is 0.375 (nc_main.cpp:126); start there and raise it only if the card has less
headroom than the tap ring needs. `--vram-experts-gb` caps the VRAM expert cache per card (nc_main.cpp:125, -1 means
auto fill); with host-resident experts the point of a cap is to leave the draft slab room, so record the chosen cap
beside the measured free VRAM.

Forbidden in this window, each refused by the engine or by this runbook:

- `--peer-device`: refused by the tap gate even with the opt-in (nc_dflash2_taps.hpp:168-172).
- `--mtp*`, `--lookup N>0`, `--dump-taps`: refused with the tensorfold capture (nc_main.cpp:959-964, exit 2).
- `--bench`: refused with a probe, exit 2 (nc_main.cpp:980-982); the benchmark is a separate boot (section 7).
- `--elastic`: `hard error on this stack`. Measured line today: nc_engine.cu:1198-1200 ("CUDA VMM (--elastic) is not
  supported on GPU <n>"), because HIP reports no VMM granularity. Earlier notes cited 1045-1047, then 1189-1191; the
  tree moved again, so `the number to trust is 1198-1200`.
- anything that touches CUDA device 0: that is Qwen4's 3080.

Environment:

    HIP_VISIBLE_DEVICES=0,1        unset CUDA_VISIBLE_DEVICES
    LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib
    HSA_OVERRIDE_GFX_VERSION=9.0.6

`Verify the loader under the production library path`, never bare ldd, which resolves /opt/rocm-6.4.4 sonames via
ldconfig. Checked today for the current standalone binary: libamdhip64.so.6 and libhipblas.so.2 come from
/opt/rocm-6.1.0/lib, librocblas.so.4 from the xnack tree, `0 "not found"`. Redo it on the rebuilt binary.

## 6 Option A contract: what a result may and may not claim

- Draft only. Nothing is verified: `verified=false, accepted_drafts=-1, committed_rows=-1`. Never report accepted=0;
  only a verify can produce that.
- `N_eff = min(N, chunk-1, 5)`, clamped and reported, never called verified. `produced_slots is always 15`, the draft
  slots of the 16-row block (nc_dflash2_probe_report.hpp:72-80). verify_slots equals N_eff for a drafted run and 0
  otherwise.
- The report is one `DPROBE` line, tag plus 8 fields, 9 whitespace-separated fields: n_requested, n_eff,
  produced_slots, verify_slots, status, ids, probs, why. ids and probs are 15 comma-separated values only for a
  drafted run, "-" otherwise.
- Destination: stderr for one-shot and HTTP, stdout only for --serve (probe_report.hpp:53-55). This window uses HTTP,
  so the line lands in run/nemochonk-probe-8010.log.
- Statuses: drafted, refused, abandoned, parked. Exit 0 for drafted, refused and a clean-drain abandon; 1 for parked,
  N > chunk-1 and a self-contradicting report; 2 for argument errors.
- `ctx 4096 and one request per boot.` A drafted result leaves the ring DraftDirty and a failed draft poisons the
  ring; an uncertain drain parks the session and the process. So one usable result per process start: a second
  drafted probe in the same session is not planned, and a park means stop and restart, not retry in place.
- The HTTP path needs the tokenizer, which the engine loads for --port, so send a prompt of at least 16 tokens.
  `The rule lives in the report builder, not in the seam`: cur_pos below the block size (16) is refused as
  `cur_pos_below_block` (nc_dflash2_probe_report.hpp:326, constant at :76). `That is a refused probe outcome, not a
  caller fault`: it keeps its DPROBE line with the why token and the process exits 0 (report.hpp:50-51). The seam's
  own `nc_dflash2_probe_ring_facts_from_ready` just restates the same threshold for a host test (seam.hpp:61).
- Not exercised at the seam, by design: no record_gdp_hist and no reset_ring in the probe path. `save_prefix_checkpoint
  is not called by the probe but the HTTP path still calls it around the request` — nc_http_server.hpp:1060 (prompt of
  16 or more tokens) and :1304 (after decode with cur_pos 16 or more) — so the checkpoint write is part of an HTTP run
  and must not be counted as probe work.

## 7 Benchmark regime run: separate boot, no probe and no tensorfold flags

Different boot from the probe. `No --tensorfold-weights, no --dflash2-draft-probe, no --dflash2-multi-gpu`, so the
probe path cannot interfere with a speed number.

Runner and its tests, re-hashed on disk:

| File | Lines | sha256 |
|---|---|---|
| tools/nemochonk_benchmark_regime.py | 1059 | `512cc04eef1d1e17ff73b592de5c3ee5603be98fa85501bbac62e3bc406dfbfa` |
| tools/test_nemochonk_benchmark_regime.py | 748 | `dc49eae87c73bcc5004165dcc397c5222d0fe69e8ce1b9d4656b3daa66b36ad7` |

`"62 tests pass" is the runner lane's report, not re-run here.` This revision of the runner widened `read_chunk_file`
(:315-344): it now keeps each block's `span` and `verifies a pinned sha256` instead of only recording it, and it refuses
a block whose text hashes to something other than the pin (:338-340).

Boot:

    out/window_binaries_20261227/standalone_gfx906_build/strata-nemochonk \
      --model /mnt/srcds/ai/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL \
      --gpus 2 --gpu-ids 0,1 --ctx 393216 --promote 3 --cpu-threads 7 \
      --port 8010 --host 127.0.0.1

Same environment as section 5, and the same conflicts: no --elastic, no --peer-device, no CUDA device 0. The one
difference from the probe leg is context: 393216 here, 4096 there, because the probe needs one small block and the
regime needs the whole growing conversation.

Regime, operator-defined (rule 45/46: the operator's shape, not an agent's): `3 cycles of 120k infill then 2k
generation, one boot, no engine reset and no context reset`. 122k per cycle over three cycles is about 366k tokens,
which is why the context is 393216.

Corpus and the pinned blocks, all from /archive/Downloads/wiki.test.raw, pinned through `--chunk-file` so the exact
cuts are fixed rather than re-derived on the day:

| Block | Characters | sha256 prefix |
|---|---|---|
| 1 | 0 - 520072 | 5b985f6d |
| 2 | 520072 - 1056625 | ca6ecb88 |
| 3 | 1056625 - 1578061 | 6d230535 |

Units matter: the spans are characters (2577112 in the file), the file is 2581180 bytes, and a byte-level cut of block
1 needs offset 520871.

`The pinned chunk file now exists`, hashed on disk:

| Item | Value |
|---|---|
| File | out/window_binaries_20261227/nemochonk_regime_chunks.json, 1,589,823 B |
| sha256 | `9d4f8accf01fa2856069c1a9a800adee18ee7cc3e5c62370f164788b5387b899` |
| Schema | `{"chunks":[{text, tokens:120000, span:[a,b], sha256}, ...]}`, three blocks |
| Blocks | 0-520072 sha 5b985f6d, 520072-1056625 sha ca6ecb88, 1056625-1578061 sha 6d230535 |
| Validated | `--dry-run` passed through the same reader the run uses |
| Generator / validator | out/window_binaries_20261227/make_nemochonk_regime_chunks.py, out/window_binaries_20261227/validate_chunks.py |

Two consequences. First, `the sha pins are now enforced at load`: read_chunk_file raises on a mismatch (:338-340), so a
different cut stops the run rather than silently measuring another corpus. Second, `out/ is gitignored` (.gitignore:260
`/out/`), so the chunk file is project-local scratch, not a committed artifact; if it is cleaned, re-derive it with the
generator and check the new sha against 9d4f8acc... before trusting a leg. Sampling: `temperature 0, greedy, seed 1,
reasoning_effort none`, `stream true`. The cumulative message list echoes each earlier assistant turn `VERBATIM,
content AND reasoning_content`; dropping either makes the prefix diverge and the engine re-prefills the whole history.

Runner invocation (it requires --engine-pid, and --coexist-pid is how Qwen4 is named as the neighbour):

    python3 tools/nemochonk_benchmark_regime.py \
      --url http://127.0.0.1:8010 --engine-pid <pid from the pid file> \
      --chunk-file out/window_binaries_20261227/nemochonk_regime_chunks.json \
      --cycles 3 --infill-tokens 120000 --max-tokens 2000 \
      --temperature 0 --seed 1 --reasoning-effort none --stream \
      --elog run/nemochonk-probe-8010.log --coexist-pid <qwen4 engine pid> \
      --confound "qwen4 prod serving on 8009" --out-dir run/nemochonk-regime-<date>

`Omit --gguf here, and if you pass it, pass a file.` Every block in the pinned chunk file carries `tokens: 120000`, and
read_chunk_file only needs a tokenizer when a count is missing (:331-334), so the run needs no GGUF at all. If a
future chunk file lacks counts, GGUFFile opens its argument as a file (tools/gguf_reader.py:92-98), so the value must be
the first shard — .../NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf (46.12 GiB on disk) — and never the
directory.

Gates the runner enforces, which are the reason the run is worth anything:

- cycle 1: cache_n == 0 (cold prefix proven).
- cycles 2 and 3: cache_n >= the previous cycle's prompt_tokens, and prompt_n == prompt_tokens - cache_n.
- predicted_n == max_tokens - 1 unless finish_reason is stop.
- a memory sampler per leg: VmHWM, minimum MemAvailable, maximum swap used, per-card maximum VRAM. `A speed figure is
  never reported without its memory cost.`

Fit, recomputed from the GGUF and from the engine's own accounting rather than carried over. `8 of the 40 layers keep
KV` (`nemochonk.attention.head_count_kv` has 40 entries, 1 at indices 3, 7, 12, 17, 22, 27, 32 and `36`, 0 elsewhere),
each with `key_length 256`, `value_length 256` at BF16. Per KV layer per token the engine reserves 2 x kv_row plus
one indexer row: `2 x 512 B + 128 x 2 B = 1280 B` (`nc_kv_row_bytes` = head_dim x 2 B, nc_kernels.cuh:228-235; the estimate at
nc_engine.cu:4618 is `2 * kv_row_b + dsa_head_dim * 2`). `Only the indexer's key row is cached, not its four query
heads` — the indexer has 4 heads x 128, but the cached row is dsa_head_dim = 128 elements (nc_config.hpp:58-59, load at
nc_engine.cu:1612-1613 splits `idx_q_dim = 4 x 128` from `idx_k_dim = 128`). Times eight layers:

| Figure | Value | Derivation |
|---|---|---|
| per token | `10,240 B = 10.0 KiB` | 8 layers x (2 x 512 B + 256 B) |
| at 393216 tokens | `3.75 GiB` | 10,240 B x 393216 = 4,026,531,840 B |
| model maximum | 1,048,576 tokens | GGUF `nemochonk.context_length` |

Earlier drafts said 10.1 KiB per token and 3.80 GiB `without a written derivation. Those are superseded by the two
figures above, which a reader can recompute from the GGUF keys and the two source lines.` The regime fits with room and
no reset is needed.

Confounds to name in the report, not to hide: `Qwen4 traffic on the 3080 and its host RAM while we run`, and any
game running. Clean venue is an idle Qwen4 with the announce completed; if Qwen4 is busy, the run waits rather than
recording a number that carries a second tenant.

## 8 Quality gate leg (PPL and KLD): separate, and not before an operator go

A third leg, separate again. `The operator decided its shape on 2026-12-27 (section 8.1): same Q4 pack against itself,
determinism only.` It still needs an operator go to `run`, and the cards stay with their holder until then.

- Tool source: engine/src/nemochonk/hip/nc_tf_probe.cu, `277 lines`, sha256
  `a28101172444c7776235edacc0be2957bcdc328c35fb9920c41383c5cf763d81` (re-hashed on disk today). It
  replaces the 259-line source 26d0fd83 and, before that, the unbuilt 2a1b5e7c, so any note quoting either of those
  is stale. `Status: BUILT, NOT GPU-RUN.` It writes teacher-forced top-K logits and logsumexp in the layout
  `engine/tests/qwen4/q4_exact.py` reads (int32 P, int32 K, ids, logits, lse).
- What changed in the source since the R5 hash: the default is now `--topk 256`, matching the Metal reference; `--job`
  path handling now splits Windows and Unix paths correctly; and `pages<0` is reported as unknown RSS instead of a
  wrapped number. All three are fixes, none of them changes the tf.bin contract.
- Binary, `FINAL`: out/window_binaries_20261227/hip_gfx906_build/nc_tf_probe, `4,385,904 B`, sha256
  `42e44e729f0b151b84ea250bcd4f0bc039ce6c03df82ac6b414dd2b0b1d1e44c`. The same bytes also sit at the earlier build
  location out/quality_probe_build_20261227/nc_tf_probe (identical sha), built in an isolated copy of
  out/final_offline_verify_20261224/hip_gfx906_link_build so the other lane's objects were not recompiled; they replace
  4385224 B / b3933d96, which described the 259-line source.
- What is proven, device-free: `ldd` under the production LD_LIBRARY_PATH resolves libamdhip64.so.6 and
  libhipblas.so.2 from /opt/rocm-6.1.0/lib and librocblas.so.4 from /home/srcds/rocm-gfx906-xnack/lib. `--help` exits
  0 with zero /dev/kfd and zero /dev/dri opens under strace; no-args and bad flags exit 2, also device-free; and
  `--tokenize --roundtrip` returns 23 ids from an 80-byte input.
- `What is NOT verified, and needs one GPU run: the runtime tf.bin layout, the ctx/prefill split and the per-row
  decode.` Until that run happens, no quality number from this tool is a measurement.
- Comparator: engine/tests/qwen4/q4_exact.py, on disk 960 lines, sha256
  4ce3ed602beed9a435157178b3863bcf276f4ad6ec1389c92538e86ea241e42c.
- Gate runner and its tests, re-hashed on disk at this revision:

| File | Lines | sha256 | Status |
|---|---|---|---|
| tools/nemochonk_quality_gate.py | 978 | `6a9b29b2b467379f1a8caf314a272fe9d1bedfad02e022137fd597c72e59e8db` | `APPROVED` at these bytes |
| tools/test_nemochonk_quality_gate.py | 1074 | `b0d9d399be9d72f86c7ab3b078774dfd12f6fc3064974a42f51524c45ad98c1b` | `APPROVED` at these bytes |

  `Both hashes were re-computed on disk at this revision and match the approval`, taken after the four non-blocking nits
  were applied, so there is no pending figure left in this section. The approval is Oracle
  ses_d472b5e98ffelBryn3Lf7OW0pK; `"95 quality tests and 62 benchmark tests pass" is the lane's report`, not re-run here,
  because this lane ran no test. The gate IDs above are quoted from these 978 lines.
- Bars, `the operator's own from 2026-11-22` (run/qgate-0218port.sh:6, and the tool defaults): `signed dPPL <= +0.5
  percent (one-sided)`, KL mean <= 0.02, KL p99 <= 1.0, top-1 >= 99 percent. They would apply only to a
  higher-precision arm, which section 8.1 rules out for this window.

Honest gate order, each a separate recorded step. `The IDs are the runner's own, quoted verbatim`
(tools/nemochonk_quality_gate.py:29-40, gate calls at :734-758 on the 978-line revision), because a runbook that
renumbers gates stops matching the tool that prints them:

| Gate (tool ID) | What it proves | Bar |
|---|---|---|
| G0-COVERAGE | both arms carry every chunk of the job manifest | counts equal |
| G0-SHAPE | every tf.bin holds its job's row count, every PPL finite | no odd row count |
| G1-IDENTITY | byte-identical tf.bin between the two arms | a gate under `--same-config` (rule 55, exact match or a bug to fix); otherwise reported as info, since two configurations are meant to differ |
| G2-NAN | no NaN or inf in logits, lse or a gen.json | none |
| G4-PPL, G4-KL-MEAN, G4-KL-P99, G4-TOP1 | parity against a higher-precision reference arm | the four bars above; `G4-PPL is a signed one-sided test` (delta <= +0.5 percent), not an absolute difference. `Not run in this window: section 8.1 chooses a same-pack determinism comparison instead` |

`There is no G3, and that is not a gap in this table.` The quality gate runner defines G0-COVERAGE, G0-SHAPE,
G1-IDENTITY and G2-NAN, then goes straight to the four G4 parity gates. Earlier drafts listed "G4" right after "G2"
without saying so, which read like a missing row. `No G3 is invented here`: a gate the tool cannot print is not a gate,
and the tokenizer basis below is a precondition checked before any leg, not a numbered gate.

### 8.1 Reference arm decided by the operator on 2026-12-27: the same Q4 pack, determinism only

`The reference arm is the same UD-Q4_K_XL pack compared against itself with --same-config.` No higher-precision arm runs,
no weights are downloaded, and `no G4 gate applies`. What the leg then proves is reproducibility, not accuracy:

| Gate | Applies | Meaning under this decision |
|---|---|---|
| G0-COVERAGE | yes | both runs carry all 8 chunks of the reference manifest |
| G0-SHAPE | yes | every tf.bin holds its chunk's row count and every PPL is finite |
| G1-IDENTITY | `yes, as a gate` | warm rerun gives a byte-identical tf.bin (rule 55); a mismatch is a bug to fix, not a number to report |
| G2-NAN | yes | no NaN or inf in logits, lse or a gen.json |
| G4-PPL, G4-KL-MEAN, G4-KL-P99, G4-TOP1 | `no` | a same-config comparison has zero expected delta, so these bars would measure nothing |

Why the higher-precision arms are out, recorded so the decision is not reopened:

| Candidate arm | State | Reason |
|---|---|---|
| UD-Q8_K_XL (an NemoChonk Q8 GGUF) | `not loadable and not on disk` | it would carry GGUF type 15 (Q8_K), and the engine's type map has no case for 15 (nc_gguf.hpp:49-66, cases 0,1,2,3,6,7,8,10-14,30,39), so the type becomes UNKNOWN and the load stops with `unsupported GGUF dtype` (nc_engine.cu:1946-1949). No NemoChonk Q8 pack exists under /mnt/srcds/ai either |
| Only pack present | `the Q4 pack itself` | its tensor types, counted on disk: F32 (type 0) 541 + 57, Q8_0 (type 8) 359 + 35, MXFP4 (type 39) 52 + 4 across the two shards — all mapped, so it loads |
| Official BF16 + MXFP4 safetensors, about 63.3 GB | `loadable, not on disk, not chosen` | the engine reads it, but it is not present here and the operator did not select it |
| llama.cpp as the reference implementation | `absent` | not installed on this box, so the llama.cpp comparison cannot be produced locally |
| Unsloth's published figures | `label only` | not reproducible here (next paragraph), never a gate |

`If a higher-precision reference arm is ever run, the bars are the operator's 2026-11-22 set unchanged` (also the tool
defaults): dPPL <= +0.5 percent one-sided, KL mean <= 0.02, KL p99 <= 1.0, top-1 >= 99 percent. `That is a standing
instruction for a future leg, not a gate in this window.`

### 8.2 Reference manifest for the determinism leg

The leg scores a fixed set, not a re-derived one:

| Item | Value |
|---|---|
| File | out/quality_gate_reference_20261227/chunks.json, 46.1 KB, sha256 `2b7c288edaf807feaf99e9acafbe2e0bf216c22511e0860f8371403fe4e933fd` |
| Set | `17 files` in all: the manifest plus 8 text chunks and their 8 id files (out/quality_gate_reference_20261227/chunks/) |
| Regime | `8 chunks x 1024 ids, prompt 512, scored 512`, so `4096 scored positions` in total, top-K 256 |
| Spans | character spans 0-4237, 4237-8969, 8969-13642, 13642-18224, 18224-23112, 23112-27536, 27536-32183, 32183-36454 |
| Corpus | /archive/Downloads/wiki.test.raw, 2577112 chars, sha `a011c050...` |
| Git stamp inside | HEAD a78d7751dd on refs/heads/nemochonk-merge, recorded by the generator |
| Reproducibility | `--created makes it byte-reproducible`: the timestamp is supplied, not read from the clock, so a regeneration with the same date gives the same bytes and the same sha |

`Re-derive only with the same --created value.` A fresh timestamp legitimately changes the manifest sha, so a diff there
is not a defect; a diff in a chunk text or an ids file is.

Label, never a pass or fail: the Unsloth UD-Q4_K_XL figure quoted in the dispatch (average top-1 98.28 percent, KLD
0.0016 against UD-Q8_K_XL over ten unpublished areas) cannot be reproduced here. No Q4 perplexity is published for
it, the corpus and the estimator are unpublished, so it stays a labelled external reference and never a gate. For our
own measured references see docs/QUANTS.md:74-82 (the Qwen3.8 quant table, header at :74, rows :76-82) and the llama.cpp comparison
in docs/UNSLOTH_Q4.md, quality heading at :192 with its table at :204-210, which is a different model file and says so.

Tokenizer basis, resolved and recorded so it is not reopened: the engine `hardcodes Tekken v15 pieces`
(nc_tekken.hpp, match_tekken_v15_piece, never reads either GGUF key), the GGUF carries tokenizer.ggml.model gpt2 (the
BPE kind) and tokenizer.ggml.pre tekken-num3 (the split rule), and the Python side accepts the pre name
(terminal/tools/strata_tokenizer.py:158). So counts come from Tekken, not from the pre value, and the engine ignores
it.

## 9 Start and stop scripts (rewritten for two cards and port 8010)

Defaults now: PORT 8010, GPUS 2, GPU_IDS 0,1, CPU_THREADS 7, CPUSET 0-7.

| Setting | Flag | Environment |
|---|---|---|
| port | `--port`, `-p` | NC_PORT |
| ctx | `--ctx` | NC_CTX |
| chunk | `--chunk`, `-c` | NC_CHUNK |
| probe count | `--nprobe`, `-n` | NC_NPROBE |
| binary | `--bin` | NC_BIN |
| Radeon cards to watch | `--cards` | NC_RADEON_CARDS |
| probe on/off | `--probe` / `--no-probe` | NC_PROBE |
| cpu threads | none | `NC_CPU_THREADS` (default 7) |
| GPU_IDS | none | `NC_GPU_IDS` (default 0,1) |
| CPUSET | none | `NC_CPUSET` (default 0-7) |

`Port, ctx, chunk and the probe count have both a flag and a variable. cpu threads, GPU_IDS and CPUSET are
environment-only`: the parser (start.sh:45-58) has no `--cpu-threads`, `--gpu-ids` or `--cpuset` at all, so a thread
count or a card list is a variable, never a flag. `HIP_VISIBLE_DEVICES=0,1 is hardcoded` in the
script (exported before the launch, and CUDA_VISIBLE_DEVICES is unset), so it is `not` overridable: changing the card
set means editing the script, and that edit is a change to record.

The default BIN now points at the fresh build, out/window_binaries_20261227/standalone_gfx906_build/strata-nemochonk
(4,696,664 B, sha 08b96643...), so a plain run boots the two-card engine. `The script also refuses a probe binary that
carries no --dflash2-multi-gpu` (a strings check, because the older binaries exited 2 with `Unknown argument` only after
the boot began). `The check is not silently skipped when the strings tool is absent`: with NC_BIN_FLAG_CHECK=1 and no
`strings` on the PATH, the script refuses and names the missing tool (:72-80), because a check that quietly does nothing
is worse than no check. `NC_BIN_FLAG_CHECK=0` skips it deliberately, and should only ever be used on a known-good
source build.

`The check must not be written as strings | grep -q.` Under `set -euo pipefail` that pipeline fails on SIGPIPE once grep
finds a match and exits, so the script would refuse a good binary. It is written as a captured variable plus a `case`
match (:75-79) for exactly that reason, and both outcomes were verified: the real window binary passes, /bin/true is
refused.

```
NC_BIN=.../out/window_binaries_20261227/standalone_gfx906_build/strata-nemochonk   # optional, now the default
NC_BIN_FLAG_CHECK=1                                                              # default
```

Start: journal/start_dflash2_probe_window_20261227.sh (probe; `--no-probe` gives the benchmark boot without probe
flags). `The preflight runs in script order, not in the order this table lists priorities`, and each refusal exits
non-zero (2 for a bad argument, 1 for a failed gate):

| Order | Check (line in the script) | Refusal |
|---|---|---|
| 1 | values are numeric, probe count 1..15, chunk >= count+1, port is not the Qwen4 port (:60-68) | bad argument, exit 2 |
| 2 | binary executable, model dir present, tensorfold dir present when probing (:69-71) | missing path, exit 2 |
| 3 | probe binary carries `--dflash2-multi-gpu`, and `strings` must exist to check it (:72-80) | refuses, names the binary, or names the missing tool, exit 2 |
| 4 | recorded pid from the pid file, and the legacy probe_window.pid (:88-97) | alive: refuses, never signals it |
| 5 | port 8010 free (:99-102) | already listening: prints the ss line and stops |
| 6 | MemAvailable (:136-137) | below 8192 MiB: refuses, before any device work |
| 7 | any process holding /dev/kfd called strata, nemochonk or glimmer (:139-140) | refuses, lists `pid <n>: <cmdline>` per holder |
| 8 | both Radeons (:142-148) | more than 1024 MiB used, or unreadable: refuses, names the card and the figure |
| 9 | Qwen4 8009 /health (:150) | not status ok: refuses (correct while the neighbour's bprime window has 8009 down; wait for their restore) |

`Only after every gate passes does it write the gate record`, run/nemochonk-probe-8010.preflight.txt, with created,
MemAvailable, per-card used MiB, Qwen4 health, port, binary path and sha256, cpuset, thread count and the probe setting
(:152-165). `A refused preflight leaves no record file`, so the refusal text itself is the evidence: copy it into the
journal. The launch itself is `setsid` plus a pid file, then it waits for the readiness line
`[nc-http] OpenAI-compatible HTTP+SSE server listening on http://<host>:<port>/v1`, verifies the pid's cmdline is the
expected binary and carries `--port 8010`, and prints the startup lines with `curl /health`.

`Pass NC_NPROBE=1 explicitly.` The script's own defaults are `NC_NPROBE=5` and `NC_CHUNK=512` (:33-34), while the
probe contract in section 5 is one request per boot. Chunk 512 is above count+1, so the boot would pass the guard and
run N=5 — a different, longer probe than the plan. `Section 5's launch line therefore reads NC_NPROBE=1`, and the
preflight file records the value that was used.

The `expert_ram_gib` figure for the record comes from the load line in the same log, `Host RAM experts: <n> GiB`
(nc_engine.cu:5556), beside `Loaded in ... | CPU=<n> thr | ... | chunk=<n>` (:5532). `The script only prints those
lines` (:235): it asserts nothing, so the owner reads the CPU and chunk values against the plan and writes the
comparison down.

Stop: journal/stop_dflash2_probe_window_20261227.sh. `It signals only the pid in the pid file`, after checking that
cmdline matches the binary and carries the same port, so the wrong pid can never be hit. TERM, 20 s, KILL only if
still alive, remove the pid file, then verify in this order: port 8010 free, both Radeons back under the used
threshold, Qwen4 8009 health status ok, and `one real completion with HTTP 200 and non-empty text` (body inspected,
not just the status code). It never matches or kills anything else, and it has no pattern sweep.

Neither script contains pgrep or pkill, by design: AGENTS.md records four incidents where an inline pattern matched
the killing command's own line.

### 9.1 Incident record: one accidental engine boot on 2026-12-27

`A start-script flag-check test started the real engine.` It happened about 21:42 local, inside the Glimmer window and
between two of their timed legs, which is why no gate refused it: no /dev/kfd holder at that instant, no `glimmer` string
in the process scan, both Radeons at 10 MiB. The script behaved as written; the test did not.

| Fact | Value |
|---|---|
| What ran | journal/start_dflash2_probe_window_20261227.sh with the real binary, while testing the new strings flag check |
| Engine pid | `880110`, port 8010, `--dflash2-multi-gpu --dflash2-draft-probe 1 --chunk 512`, taskset 0-7 |
| Log size | 315 B, `3 lines`: tokenizer loaded (262144 vocab, 0.48 s), model header ("40 blocks: 32 GDP, 8 DSA, 28 MoE, 4 Dense, H=3072 on 2 GPU(s)"), probe N line (`N=1 effective N_eff=1 of 15 produced slots`) |
| Model load | `none`; `Host RAM experts` never printed, so the load did not reach expert placement |
| GPU allocation | `none observed`; the stop script reported both Radeons at 10 MiB |
| How it ended | journal/stop_dflash2_probe_window_20261227.sh: TERM to 880110, pid gone, 8010 free, card2 10 MiB, card3 10 MiB, Qwen4 8009 health ok and one real completion HTTP 200 (49 chars) |

`What was not hurt, and what would have been.` Qwen4 prod was never touched and answered a real completion immediately
after. Nothing was measured, so no number from this window can be contaminated by it. The risk it did create was
Glimmer's: a two-card engine could have come up in the middle of their leg. It did not allocate, so their legs were not
disturbed.

`Later card readings are Glimmer's, not this incident's.` A reading of 10.6 GiB on card2 and 10.8 GiB on card3 later in
the evening is Glimmer's 145k legs holding the cards, not residue from pid 880110; the incident's own exit state was
10 MiB on both cards.

`The lesson, applied:` a preflight cannot protect against a script its owner starts by hand while another lane holds the
cards between legs. `Check the lock file, not only the live processes`, before any manual invocation, and never run the
start script against the real binary as a "test" — a stub binary tests the same code paths.

## 10 Close-out, before the window is called finished

1. Re-hash the engine binary you actually booted and record its sha256 beside the source shas (nc_engine.cu
   `c5ff3dcd...`, 6518 lines; nc_main.cpp `fcf68e6c...`, 1376 lines). Expected:
   `08b9664397aba7c8a7b77cc7cf2ceb831007f8670b7c13e73077d963b133b4f0`, 4696664 B. `If it differs, stop and say so`
   before any measurement: different bytes are a different engine, and any note quoting 739fab3f describes the old one.
2. Copy the startup lines: `vram_experts`, `expert_ram_gib`, `kv_state_gib` per card, `chunk`.
3. Record memory for every leg: VmHWM, minimum MemAvailable, maximum swap used, per-card VRAM high-water.
4. Record the DPROBE line verbatim if the probe drafted, or the refusal why token if it declined.
5. Qwen4: health ok and one real completion with HTTP 200 and non-empty text. Prod untouched, prod config untouched.
6. Update brainfile.txt with the facts above, the gate record path and the one item still open: the first GPU run.
7. Oracle review of the `results` before any follow-up work is planned. The engine change set is already approved
   (section 4); what this item covers is the window's own numbers.
8. Lock file reset, window announced released to both lanes.
9. Nothing left running: no engine, no launcher, no helper. Confirm with the port check and the pid file being gone.
10. Quality probe (section 8): if it ran, re-hash the probe you booted against `42e44e72...`
    (out/window_binaries_20261227/hip_gfx906_build/nc_tf_probe, 4,385,904 B; source a2810117..., 277 lines) and move
    its status from BUILT NOT GPU-RUN to "GPU-run, layout verified" only if the tf.bin layout, the ctx/prefill split
    and the per-row decode all checked out. If the neighbour's bprime window or the cards' holder suspended it, say so
    and leave the status as it is.
