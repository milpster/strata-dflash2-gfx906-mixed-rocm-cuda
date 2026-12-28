GPU window runbook: host expert RAM budget and device-local draft probe, 2026-12-28
repo /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge
two opt-in features to validate on 2x Radeon VII gfx906 beside Qwen4 prod on the 3080
status: ONE WINDOW RUN, ZERO MEASUREMENTS; FIX WRITTEN, NOT MEASURED, NO NEW WINDOW OPEN. Window
20261228-nemochonk-budget-probe opened 13:54:29, aborted 14:00, closed 14:08:49. The zero-fit load refusal it hit is
fixed in a build that is still uncommitted and under final Oracle approval: see AFTER ACTION below for what happened,
and AFTER ACTION 2 at the end for what the fixed build should do. Nothing has been measured on the fixed build.
Leg order is set by the RAM arithmetic in 1.5: 12 GiB first, 24 GiB only if its 35 GiB gate clears on the day.

AFTER ACTION, window 20261228-nemochonk-budget-probe (2026-12-28)
  opened 13:54:29, aborted 14:00, closed 14:08:49. Output: ZERO measurements.
  Leg B 12 GiB   refused at load, no budget line, no overflow. The budget is one global number spent per GPU in
                 load order, so GPU0 takes all 12 GiB and GPU1 refuses (nc_engine.cu:2429, 5685-5697). BLOCKED on
                 a code fix; the streaming arithmetic in section 3 was never reached.
  Leg A 24 GiB   gate-refused on MemAvailable, which section 1.5 predicted. A recorded refusal is the result.
  Leg C probe    aborted before readiness: the operator stopped it 17 s in, before any refusal line printed. The same
                 zero-fit refusal is expected by the code path, but it was NOT measured. BLOCKED on the same fix.
  Leg D quality  skipped because the window was aborted by the operator at 14:00, before any venue was left for it.
The annotations marked "2026-12-28" below say which expectations the day proved wrong and which legs need the fix
first. Nothing in this file was confirmed on hardware by that window.

Scope of this window: only these two flags, on this box, beside a production Qwen4 that is never stopped.
(a) 4ff733e196  --host-experts-gb F, host expert RAM budget, engine/include/strata/nemochonk/nc_host_expert_budget.hpp
(b) 74d8132013  --dflash2-draft-probe-device-state, device-local seq/probs plan for the draft probe
Nothing is promoted. The window measures and records; the operator decides every promotion.

===============================================================
1. PRECONDITIONS AND PREFLIGHT (all must pass, in this order)
===============================================================

1.1 Host reboot for card2, and how to prove it
Card2 is 0000:04:00.0 (drm card2). Card3 is 0000:09:00.0 (drm card3).
Card2 reset eight times on 2026-12-27/28 and needs an OPERATOR HOST REBOOT before any two-card GPU work.
Measured by this lane on 2026-12-28 06:07, before that reboot:
  journalctl -k --since '2026-12-28 02:00' | grep -c '0000:04:00.0: ring page0 timeout'  -> 4099
  journalctl -k --since '2026-12-28 02:00' | grep -c '0000:09:00.0: ring page0 timeout'  -> 0
  kernel coredumps for card2 start 03:49:29 and repeat about every 2 s through 06:08
  card2 VRAM held 12,727,951,360 B with zero /dev/kfd holders; card3 6,105,214,976 B
That is a card that is still failing: do not take it into a window on the strength of an idle reading of one card.

Gate: boot_id and uptime must both be newer than the reboot.
  cat /proc/sys/kernel/random/boot_id
  cut -d' ' -f1 /proc/uptime
Pre-reboot values recorded here, so the change is checkable:
  boot_id ed52de5b-326b-4a0e-b28b-3186f57d1fef, btime 2026-12-28 02:00:46 CET, uptime 14437 s
PASS = a DIFFERENT boot_id and an uptime under about 600 s. Anything else: stop and ask the operator.
A waived uptime gate must be DECLARED, never quietly skipped: record in the window record the boot_id, the btime, the
count from the line below and why the operator waived it. An undeclared waiver is indistinguishable from a gate that
was never run, and no later reader can tell the difference.
Then re-check the log for resets after the reboot, and refuse the window on any new line:
  journalctl -k --since '@<btime>' | grep -c '0000:04:00.0'

1.2 Cards idle
  for c in card2 card3; do printf '%s ' "$c"; cat /sys/class/drm/$c/device/mem_info_vram_used; done
PASS = both about 10 MiB (10485760 B is the idle reading this box shows). Any figure above 1 GiB: stop.
The 2026-12-27 window saw 12.7 GiB and 6.1 GiB held by nobody; only a reboot cleared it.

1.3 No /dev/kfd holder
  for p in /proc/[0-9]*; do for fd in $p/fd/*; do t=$(readlink $fd 2>/dev/null||true); case $t in /dev/kfd*) printf 'pid %s ' "${p##*/}"; tr '\0' ' ' < $p/cmdline | cut -c1-120; echo;; esac; done; done
PASS = no output, or only the scanning shell. A strata, nemochonk or glimmer holder means another lane owns the cards.

1.4 Port 8010 free, 8009 up and answering for real
  ss -H -ltn 'sport = :8010'    # PASS = no line
  ss -H -ltn 'sport = :8009'    # PASS = one listener
  curl -sS --max-time 5 http://127.0.0.1:8009/health
PASS health = {"status": "ok", ... "model": "qwen4-35b-a3b-gsq-rco-q4_k_s" ...}
Health is not proof. Send one real completion and require HTTP 200 with non-empty text, body inspected:
  curl -sS --max-time 300 -o run/qwen4-check.json -w '%{http_code}\n' \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen4-35b-a3b-gsq-rco-q4_k_s","messages":[{"role":"user","content":"Reply with the single word ready."}],"max_tokens":16,"stream":false}' \
    http://127.0.0.1:8009/v1/chat/completions
  python3 -c 'import json;d=json.load(open("run/qwen4-check.json"));m=d["choices"][0]["message"];print(repr((m.get("content") or "")+(m.get("reasoning_content") or "")))'
PASS = 200 and a non-empty string. Recorded 2026-12-28: 8009 listener pid 2917150, engine pid 2917168, model
qwen4-35b-a3b-gsq-rco-q4_k_s, health ok, 3080 at 7241 of 8192 MiB. Pids change on every restart: never key a gate to a pid.

1.5 Host RAM, and the arithmetic that decides which budget can run today
  awk '/^MemAvailable:/ {printf "%d MiB  %.2f GiB\n", $2/1024, $2/1048576}' /proc/meminfo
Re-measured on this box on 2026-12-28 with Qwen4 up, because the design's coexistence figures are operator numbers
from an earlier window (design R9) and must not be carried over:
  MemTotal            62.15 GiB (65,171,796 kB)
  MemAvailable        about 28.8 GiB. Samples read on disk: 30,154,384 kB = 28.76 GiB at 06:07,
                      30,258,740 kB = 28.86 GiB at 06:43
  Qwen4 engine        VmRSS 25,629,048 kB = 24.4 GiB, VmSwap 0 kB (pid 2917168). The design assumed 16.35 GiB RSS
                      plus 1.44 GiB swap: 8.1 GiB short on RSS (3.3 GiB above the design's 17.8 GiB total), and
                      wrong about swap
  swap                about 321 MiB used of 96 GiB
Three numbers govern a leg, and they are not the same number:
  gate    the pre-boot requirement, derived as arena + ~2 GiB engine + the 8 GiB floor
  after   what MemAvailable should read once the model is loaded
  abort   MemAvailable < 8 GiB (8192 MiB) at any sample during a leg, or swap growth above 2 GiB
The subtraction, so the gate cannot be argued with:
  budget 24 GiB  ->  24 + 2 = 26 GiB engine RAM;  28.8 - 26 = about 2.8 GiB left, BELOW the 8 GiB floor
  budget 12 GiB  ->  12 + 2 = 14 GiB engine RAM;  28.8 - 14 = about 14.8 GiB left, clears the floor
So with Qwen4 up at its present 24.4 GiB the 24 GiB leg cannot run today. Its gate is 35 GiB and the box reads about
28.8 GiB, so the leg refuses by design and that refusal is a legitimate first result of the window.
  gate, Leg A at 24 GiB:  MemAvailable >= 35 GiB = 35840 MiB
  gate, Leg B at 12 GiB:  MemAvailable >= 24 GiB = 24576 MiB, which this box passes today
Do not lower a gate to make a leg run, and do not shrink --ctx to buy RAM: the regime's 393216 is the operator's.
The 2026-12-27 window failed exactly here with a 44.62 GiB host arena, MemAvailable down to 768-987 MiB and swap at
18-19 GiB. Bound that, not the gate.

The start script's own floor is NC_MEMAVAIL_MIN_MIB, default 8192 (journal/start_dflash2_probe_window_20261227.sh:46).
That default is the abort floor, not a leg gate, so the preferred route enforces nothing stricter unless it is passed:
  NC_MEMAVAIL_MIN_MIB=35840    Leg A at 24 GiB
  NC_MEMAVAIL_MIN_MIB=24576    Leg B at 12 GiB
Pass the value for the leg you are running and let the script refuse. A hand-computed check that is never passed to the
script leaves the preflight record claiming an 8 GiB gate.

Primary leg, decided by this arithmetic and recorded so nobody has to redo it: Leg B at 12 GiB is the leg the RAM
arithmetic allows; Leg A at 24 GiB runs only if Qwen4's footprint drops or the operator accepts a different venue. Run
Leg B first and Leg A as the second leg if the gate clears at the time.
2026-12-28: neither leg measured, for different reasons. Leg A was gate-refused exactly as predicted here. Leg B passed
its gate and then refused at load on the GPU1 zero-fit bug (section 3), so RAM arithmetic was never the binding
constraint on the day the code was.

1.6 Window lock, evidence directory, and the neighbours
  Create both filesystem facts at window open, before anything else, so no later command can fail on a missing path:
    mkdir -p out/nemochonk_window_20261228
  lock file /mnt/srcds/Strata/run/gfx906-window-owner.lock
  The file DOES NOT EXIST as of 2026-12-28 06:07. Create it at window open with these five lines:
    owner=nemochonk-window-owner
    window_id=20261228-nemochonk-budget-optiona-1
    created=<ISO 8601>
    window_end=<ISO 8601>
    p2p_active=1
Then announce window_id and window_end to both lanes and wait for an answer. Until both answer, the window is not open:
    Glimmer  ses_d580506bbffeFBaoX96E1u7JEp   confirm no engine of theirs is running and none starts before window_end
    Qwen4    ses_d52ddaec5ffeyPsu0SzOGtveuy   confirm no 8009 stop/restore and no 8101 benchmark inside window_end
The Qwen4 session id ses_d52ddaec5ffeyPsz0SzOGtveuy that earlier notes carry is WRONG; use the one above.
On close: restore the file to a plain free state (owner=none) and announce the release to both lanes.
Checking the lock is not optional: the 2026-12-27 incident (old runbook section 9.1) was a hand-started boot that no
live-process gate refused while another lane held the cards between legs.

1.7 Binaries: prove the sha does not depend on the build directory
Commit line, stated so it cannot be misread: the engine sources are commit 4ff733e196 ("[Engine] add opt-in host
expert RAM budget"). git log -1 on the branch prints 9f5d031af7, and that commit touches brainfile.txt ONLY, so
  git diff 4ff733e196 9f5d031af7 --name-only -- engine/ | wc -l   -> 0
is the check to run. Never read git log -1 as the engine commit: it is a bookkeeping commit on top.
Two binaries are already built from exactly those bytes, in out/window_binaries_20261228 (its BUILD_NOTES.txt, section
2 and 9, has the whole record, including the two-line sha comparison):
  engine   out/window_binaries_20261228/standalone_gfx906_build/strata-nemochonk   4,716,824 B
           sha256 fbb6f6b2c36a34cb54cf56a87b92a179a02f5ecabfa4e93cfcdd2135f96ab7a9   mtime 2026-12-28 06:06:32
  probe    out/window_binaries_20261228/hip_gfx906_build_probe/nc_tf_probe        4,404,544 B
           sha256 9394aa22567ad9952a2bbadca74a60c396608e06ab40d3009f9fe0b57ae5869c   mtime 2026-12-28 06:08
The engine sha is also what out/host_ram_budget_gfx906_20261228/strata-nemochonk carries (05:27:53), i.e. the same
bytes from a different build directory. That agreement is the property to re-prove once, in a directory that does not
exist yet, because a build into an existing tree is a no-op and proves nothing:
  export PATH=/opt/rocm-6.1.0/bin:$PATH
  taskset -c 0-7 nice -n 10 cmake -S engine/src/nemochonk -B out/sha_proof_20261228/standalone -G Ninja \
    -DNEMOCHONK_HIP=ON -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 \
    -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0 \
    -DCMAKE_HIP_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem /opt/rocm-6.1.0/include" \
    -DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF
  taskset -c 0-7 nice -n 10 cmake --build out/sha_proof_20261228/standalone -j 6 --target strata-nemochonk
  sha256sum out/sha_proof_20261228/standalone/strata-nemochonk \
            out/window_binaries_20261228/standalone_gfx906_build/strata-nemochonk
-DNEMOCHONK_HIP=ON is mandatory: without it the standalone CMake takes the CUDA branch and nvcc builds nc_engine.cu.
Time, measured on these bytes today rather than estimated: standalone BUILD_TARGET=strata-nemochonk BUILD_EXIT=0
WALL_S=32, and the HIP-route nc_tf_probe target 39 s, both at -j 6 with taskset -c 0-7 nice -n 10
(out/window_binaries_20261228/standalone_pass.status and probe_pass.status). A cold tree needs the configure step too,
so give it a few minutes and run it backgrounded.
PASS = all three shas equal: out/sha_proof_20261228/standalone/strata-nemochonk, out/window_binaries_20261228/
standalone_gfx906_build/strata-nemochonk and out/host_ram_budget_gfx906_20261228/strata-nemochonk, all fbb6f6b2.
If the fresh tree differs, STOP: do not measure on bytes you cannot account for; record the difference as a finding
and ask the operator before continuing.
2026-12-28: this proof was SKIPPED by that window and no record was written either way. The item must be executed or
explicitly declared skipped with the operator's reason in the window record. Silence is not a pass, and an unproven
build directory stays unproven for every number taken from the binary.

Device-free checks on the built binary, all before any boot:
  sha256sum <bin>
  strings -a <bin> | grep -c -- '--host-experts-gb'                    # expect 11 on fbb6f6b2
  strings -a <bin> | grep -c -- '--dflash2-draft-probe-device-state'   # expect 5
  strings -a <bin> | grep -c -- '--dflash2-multi-gpu'                  # expect 5
  LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib ldd <bin> | grep -E 'amdhip64|hipblas|rocblas|not found'
PASS ldd = libamdhip64.so.6 and libhipblas.so.2 from /opt/rocm-6.1.0/lib, librocblas.so.4 from
/home/srcds/rocm-gfx906-xnack/lib, zero "not found". Verified for fbb6f6b2 on 2026-12-28.
  <bin> --help | grep -n -E 'host-experts-gb|dflash2-draft-probe|dflash2-draft-probe-device-state'
Flag names confirmed from that help output on 2026-12-28; quote these lines in the report:
  "  --host-experts-gb F    Cap the host RAM expert arenas (all MoE layers together) in GiB; experts past
                           the cap are read from the GGUF on demand (-1 = no cap, default)"
  "  --dflash2-draft-probe N"
  "  --dflash2-draft-probe-device-state"   takes NO value; exits 2 without --dflash2-draft-probe N, and with --bench
Do NOT boot out/window_binaries_20261227/standalone_gfx906_build/strata-nemochonk (sha 08b96643): it carries neither
flag (strings counts 0 and 0). Do NOT boot out/option_a_device_state_gfx906_20261228/strata-nemochonk (sha 37f745ae):
it has the probe flag but no --host-experts-gb, so it cannot run Leg A at all.

1.8 Environment for every boot, unchanged
  export LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib
  export HSA_OVERRIDE_GFX_VERSION=9.0.6
  export HIP_VISIBLE_DEVICES=0,1
  unset CUDA_VISIBLE_DEVICES
  taskset -c 0-7, and --cpu-threads 7 on the command line. Never pin 8-15: that is Qwen4's.
Never CUDA device 0: that is Qwen4's 3080. Port 8010 only: never 8009, never 8101.
Refusals to expect, checked on this tree rather than remembered:
  --elastic     "CUDA VMM (--elastic) is not supported on GPU <n>" at nc_engine.cu:1229: HIP reports no VMM
                granularity, so the flag is a load error on this box
  --peer-device the tap gate refuses it with the multi-GPU opt-in on, nc_dflash2_taps.hpp:168-171
                ("DFlash2 tap capture conflicts with peer_device=<n> (no peer expert device)")
  --mtp*, --lookup N>0, --dump-taps  refused with the tensorfold capture, exit 2
  --bench       refused with a draft probe, exit 2

===============================================================
2. LEG A: two-card boot with --host-experts-gb 24 (runs only if its gate clears)
===============================================================

Order of legs, fixed by the section 1.5 arithmetic and not by preference:
  1st  Leg B at 12 GiB (section 3), which this box can hold today at about 14.8 GiB left
  2nd  Leg A at 24 GiB (this section), only if MemAvailable reads 35 GiB or more when you get to it
  then Leg C (section 4) at the same cap the venue holds, then Leg D (section 5) if there is room
A refused Leg A is a result, not a gap: record the gate refusal, the MemAvailable reading and the Qwen4 VmRSS that
caused it, then move on.

2.1 Boot
Direct command, the form to quote in the report:
  taskset -c 0-7 out/window_binaries_20261228/standalone_gfx906_build/strata-nemochonk \
    --model /mnt/srcds/ai/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL \
    --host-experts-gb 24 --ctx 393216 --gpus 2 --gpu-ids 0,1 --promote 3 --cpu-threads 7 \
    --port 8010 --host 127.0.0.1
Preferred route, because it runs its own preflight and writes the gate record. Its gates, in script order, so nothing
is assumed about a count: values numeric and the probe count in range and the port not Qwen4's (:60-68) / binary,
model dir and tensorfold dir present (:69-71) / the probe strings check (:72-80) / no live pid in the pid files
(:88-97) / port 8010 free (:99-102) / MemAvailable (:136-137) / no strata, nemochonk or glimmer holder of /dev/kfd
(:139-140) / both Radeons under NC_VRAM_FREE_MAX_MIB (:142-148) / Qwen4 8009 health ok (:150).
  NC_PROBE=0 NC_CTX=393216 NC_MEMAVAIL_MIN_MIB=35840 \
  NC_BIN=out/window_binaries_20261228/standalone_gfx906_build/strata-nemochonk \
  NC_EXTRA_ARGS="--host-experts-gb 24" journal/start_dflash2_probe_window_20261227.sh
NC_MEMAVAIL_MIN_MIB=35840 is the leg's gate and must be passed: the script default is 8192, which is the abort floor
and would let a boot start with 2.8 GiB projected to be free after load.
2026-12-28: this gate cannot clear at present. Qwen4 holds 23.6-24.4 GiB RSS and the box reads about 27-28 GiB
MemAvailable, so the 35,840 MiB requirement is short by 6-8 GiB. Expect the refusal, record the MemAvailable reading
and the Qwen4 VmRSS that caused it, and stop treating it as a failed leg. Only a stopped Qwen4 or a changed venue
clears it, and neither is this window's decision.
The start script exports the environment itself, writes run/nemochonk-probe-8010.pid and
run/nemochonk-probe-8010.preflight.txt, and waits for
  [nc-http] OpenAI-compatible HTTP+SSE server listening on http://127.0.0.1:8010/v1
A refused preflight writes no record file: copy the refusal text into the journal as the evidence.

2.2 Expected new stderr line, exact wording
Printed once, only when the flag is set, after the load lines, suppressed by --quiet
(formatter nc_host_expert_budget.hpp nc_host_budget_report_line, called at nc_engine.cu 5834-5847):

  [nc] Host expert budget: 24.00 GiB | host-only 7672/7672 resident (23.88 GiB) | vram copies 38/6664 (0.12 GiB, promotion source) | arena 23.88 GiB total | streamed 0 experts (0.00 GiB)

Field by field, so a mismatch is readable rather than mysterious:
  24.00 GiB             the cap given
  host-only R/T         phase 1 residents and phase 1 total, with their GiB
  vram copies R/T       phase 2 residents and phase 2 total, with their GiB and the words "promotion source"
  arena X GiB total     the summed host_arena_bytes actually mapped, i.e. what the cap really limited
  streamed N experts    phase 1 misses and their GiB; this field IS the overflow count
Three honest notes about the numbers:
  the design record's worked example prints "arena 24.00 GiB total", but the code formats the summed
  arena_bytes, so expect about 23.88 GiB here. Read the field, record what prints, and note the difference in the
  report instead of adjusting it.
  2026-12-28: the whole line above is the design's context-dependent example, not a prediction for this box at this
  context. At ctx 393216 the host need measured in this window's preparation was 44.62 GiB, so "24 GiB holds all
  host-only experts" is false at this context on 2 GPUs and the phase-2 count is far larger than 38/6664. Take every
  figure from the placement line the engine actually prints; never carry 7672/7672, 38/6664 or 23.88 into a report.
  The R/T counts also depend on the real slots per card on the day, which is a second reason to read the line.

2.3 Checkpoint pass, before any benchmark
Read these from the same log and write them into the leg record:
  [nc] Loaded in ... | CPU=7 thr | ... | chunk=...      threads must read 7
  [nc]   GPU 0 ... experts ... slots / GPU 1 ...         per-card expert slots
  [nc]   Total VRAM experts: N/14336 (... peer=0) | Host RAM experts: X.XX GiB
  the Host expert budget line above, verbatim
Gates:
  streamed 0 experts        the whole point of budget 24; anything else means the budget did not cover phase 1
  no swap growth            /proc/<pid>/status VmSwap stays small; compare with the pre-boot reading
  MemAvailable recorded     take it at load end; with budget 24 expect about 2.8 GiB left, which is why the
                            section 1.5 gate is 35 GiB before the boot
  per-card VRAM             read /sys/class/drm/cardN/device/mem_info_vram_used; both under 16384 MiB
  engine RSS and swap       grep -E 'VmHWM|VmRSS|VmSwap' /proc/<pid>/status
If streamed > 0 while the budget was 24, that is the finding: stop the leg, record the line, and do not claim that
nothing is read from disk during a step. At 12 GiB streamed > 0 is the expected, wanted result; see section 3.

2.4 Benchmark regime, operator-defined and unchanged (rules 45 and 46)
No separate boot is needed: this leg carries no probe flags, so the probe path cannot interfere. The same command runs
against the 12 GiB boot of section 3 with --out-dir out/nemochonk_window_20261228/legB_regime; the numbers are never
compared across the two caps (section 3 says why).
The regime is the operator's: 3 cycles, 120k infill then 2k generation, one boot, no engine reset, no context reset.
  python3 tools/nemochonk_benchmark_regime.py \
    --url http://127.0.0.1:8010 --engine-pid <pid from run/nemochonk-probe-8010.pid> \
    --chunk-file out/window_binaries_20261227/nemochonk_regime_chunks.json \
    --cycles 3 --infill-tokens 120000 --max-tokens 2000 \
    --temperature 0 --seed 1 --reasoning-effort none --stream \
    --elog run/nemochonk-probe-8010.log --coexist-pid <qwen4 engine pid> \
    --confound "qwen4 prod serving on 8009" --out-dir out/nemochonk_window_20261228/legA_regime
--engine-pid is required; --coexist-pid names Qwen4 as the neighbour. Omit --gguf: every block in the pinned chunk
file carries tokens 120000, so no tokenizer count is needed. If a future chunk file lacks counts, --gguf takes the
first shard FILE, never the directory.
Pinned inputs, re-hashed on disk on 2026-12-28:
  out/window_binaries_20261227/nemochonk_regime_chunks.json  1,589,823 B  sha256 9d4f8accf01fa2856069c1a9a800adee18ee7cc3e5c62370f164788b5387b899
  tools/nemochonk_benchmark_regime.py  1059 lines  sha256 512cc04eef1d1e17ff73b592de5c3ee5603be98fa85501bbac62e3bc406dfbfa
  blocks: 0-520072 sha 5b985f6d, 520072-1056625 sha ca6ecb88, 1056625-1578061 sha 6d230535 (character spans)
The sha pins are enforced at load, so a different cut stops the run instead of measuring another corpus.
Runner gates: cycle 1 cache_n == 0; cycles 2 and 3 cache_n >= the previous prompt_tokens and prompt_n ==
prompt_tokens - cache_n; predicted_n == max_tokens - 1 unless finish_reason is stop; and a memory sample per leg.
Record per leg: tps, ttfb, max_rss_mib, min_avail_mib, max_swap_used_mib, per-card max VRAM. A speed figure never
travels without its memory cost. Evidence lands in <out-dir>/records.json.

2.5 Stop Leg A
  NC_BIN=out/window_binaries_20261228/standalone_gfx906_build/strata-nemochonk NC_PORT=8010 \
    journal/stop_dflash2_probe_window_20261227.sh
The script signals only the pid in the pid file, after matching the cmdline to the binary name and to --port 8010.
It then verifies in order: 8010 free, both Radeons back under 1024 MiB, 8009 health ok, and one real completion with
HTTP 200 and non-empty text. It contains no pgrep and no pkill.
NEVER run /mnt/srcds/Strata/stop-prod.sh or stop-all.sh: stop-prod.sh:19 and stop-all.sh:33 pattern-match
"strata --serve", which is exactly Qwen4's engine, so either one kills prod.

===============================================================
3. LEG B: 12 GiB budget, forced overflow (BLOCKED, two-GPU zero-fit bug)
===============================================================

Purpose, two things at once: prove the budget bounds the footprint to something this box can hold beside Qwen4, and
prove the overflow path works, i.e. streamed > 0 with a coherent reply that used a streamed expert.
Why 12 GiB is the primary leg: the section 1.5 subtraction leaves about 14.8 GiB after a 12 GiB arena, against about
2.8 GiB after a 24 GiB arena. 12 GiB is the leg the box can actually take today.
Boot the same way, with the gate that belongs to this cap:
  NC_PROBE=0 NC_CTX=393216 NC_MEMAVAIL_MIN_MIB=24576 \
  NC_BIN=out/window_binaries_20261228/standalone_gfx906_build/strata-nemochonk \
  NC_EXTRA_ARGS="--host-experts-gb 12" journal/start_dflash2_probe_window_20261227.sh
2026-12-28 BLOCKED ON THE CODE, not on the venue. This leg cannot run at all until the budget stops being one global
number spent per GPU in load order. Measured on the day: GPU0 absorbs the full 12 GiB (nc_engine.cu:2429), then GPU1
refuses at load with
  "host expert arena budget is too small" ... "cap 12.00 GiB, 0.00 GiB left"   (nc_engine.cu:5685-5697)
with no budget report line printed and no overflow. A two-GPU boot at any cap below the total host need fails this way;
the single-GPU path would not, which is why the bug stayed invisible.
Do not compute expectations against the numbers below until that is fixed and this leg is re-run. The ~3856 / ~3816
counts are derived from the single global cap the code does not in fact honour per GPU, so they must be re-derived
from the fixed placement, and from the 44.62 GiB host need at ctx 393216 rather than the design's 24 GiB example.
  Original arithmetic, kept only as what the fix must make reachable:
  phase 1 fills 12 GiB with the hottest ~3856 of the 7672 host-only experts, phase 2 gets nothing, about 3816 stream
  the report line then reads a nonzero "streamed N experts (X.XX GiB)" and a smaller arena field
Gates:
  streamed > 0                   otherwise the budget did not overflow and the leg proves nothing
  HTTP 200 and a coherent reply  one request with real text; record status and the body path
  no pread error in the log      no "pread failed on GGUF shard", no "poisoned", no NaN
  promote path exercised         --promote 3 is on; a promoted overflow expert reads into h_promo_ring from the
                                 file and takes a VRAM slot, never growing the arena
  timing recorded and named: one streamed expert costs two synchronous preads, plus two conversion temporaries for
  MXFP4, on the inference thread. The read is NOT interruptible: a client disconnect is honoured at the next request
  boundary, not inside a read. Say that in the report rather than calling a slow step a hang.
The operator regime runs against this boot too, with its own record directory and the same arguments as 2.4:
  ... --elog run/nemochonk-probe-8010.log --confound "qwen4 prod serving on 8009" \
    --out-dir out/nemochonk_window_20261228/legB_regime
Whether the regime is run at 12 GiB or at 24 GiB is the operator's call and is recorded, not inferred: a regime at 12 GiB
carries streamed experts through every cycle, which is exactly the streaming cost 11.5 predicts, so its tps is not
comparable with a 24 GiB run's tps. Label which cap produced which number.
Keep this leg short: one request, one memory sample, stop with the same pidfile script.

===============================================================
4. LEG C: Option A device-local probe (the second feature)
===============================================================

2026-12-28: this leg is BLOCKED on the same zero-fit accounting as Leg B, on the strength of the code path, not of
this leg's own log. The window's Leg C boot was stopped by the operator 17 s after start (14:00:20 -> 14:00:37) and its
stderr carries no ERROR line at all, so no refusal was ever printed for it. What is measured is Leg B's refusal at the
same cap; what is inferred is that Leg C would refuse the same way. Fix the budget code first.
One boot, one request, one result. The probe contract is unchanged: ctx 4096, N_eff = min(N, chunk-1, 5), one usable
result per process start, and a prompt of at least 16 tokens, because a position below the block size is refused as
cur_pos_below_block (still a DPROBE line with that why token, exit 0).

4.1 Boot
The cap here must be one the venue holds, chosen from the same subtraction as section 1.5 and written down beside it:
  --host-experts-gb 12  ->  14 GiB engine RAM, about 14.8 GiB left: NOT "runs today" as of 2026-12-28, see below
  --host-experts-gb 24  ->  26 GiB engine RAM, about 2.8 GiB left: only if the 35 GiB gate clears first
Neither cap holds every host-only expert at ctx 393216 (44.62 GiB of host need was measured), so overflow is certain
at both. The probe needs no such thing anyway: one 16-row block, one request. Use 12 unless Leg A's gate passed.
2026-12-28 BLOCKED, by inference rather than by its own measurement: the zero-fit path gives GPU0 the whole global cap
(nc_engine.cu:2429) and then GPU1 refuses at nc_engine.cu:5685-5697, which is what Leg B's log shows. This leg's boot
was aborted 17 s in, before any such line printed, so the same refusal is EXPECTED here but was not observed. Section
4.1 therefore runs only after the zero-fit fix, not before it.
  NC_PROBE=1 NC_NPROBE=1 NC_CHUNK=512 NC_CTX=4096 NC_MEMAVAIL_MIN_MIB=24576 \
  NC_BIN=out/window_binaries_20261228/standalone_gfx906_build/strata-nemochonk \
  NC_EXTRA_ARGS="--dflash2-draft-probe-device-state --host-experts-gb 12" \
  journal/start_dflash2_probe_window_20261227.sh
Swap the cap to 24 and NC_MEMAVAIL_MIN_MIB=35840 together, never one without the other, if the 24 GiB leg has already
passed its gate in this window. Record the cap actually used with the arithmetic that allowed it.
The script adds, in this order:
  --model /mnt/srcds/ai/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL
  --tensorfold-weights /mnt/srcds/ai/NemoChonk-Nano-95B-A7B-DFlash2 --dflash2-multi-gpu --dflash2-draft-probe 1 --chunk 512
  --gpus 2 --gpu-ids 0,1 --port 8010 --host 127.0.0.1 --ctx 4096 --cpu-threads 7 --promote 3
  ... then NC_EXTRA_ARGS, which is why the two new flags ride in that variable
Pass NC_NPROBE=1 explicitly: the script's own default is 5, and the contract is one request per boot.
--tensorfold-weights must point at /mnt/srcds/ai/NemoChonk-Nano-95B-A7B-DFlash2, never /mnt/srcds/dflash2/checkpoint.
The budget flag belongs in this boot too: without it the probe boot pays the 44.62 GiB host-expert footprint that
stopped the 2026-12-27 window, and these two cards cannot hold it.
NC_BIN_FLAG_CHECK=1 (the default) refuses a binary without --dflash2-multi-gpu; it is a strings check, so the
strings tool must exist or the script refuses and names it.

4.2 One request, at least 16 tokens
  curl -sS --max-time 900 -o out/nemochonk_window_20261228/legC_response.json -w '%{http_code}\n' \
    -H 'Content-Type: application/json' \
    -d '{"model":"nemochonk","messages":[{"role":"user","content":"Explain in two sentences why a mapped host buffer can be read stale by a CPU after a kernel writes it."}],"max_tokens":32,"stream":false}' \
    http://127.0.0.1:8010/v1/chat/completions

4.3 Expected DPROBE line, and what it does NOT say
One line on stderr for the HTTP path, so it lands in run/nemochonk-probe-8010.log. Exactly nine whitespace-separated
fields:
  DPROBE n_requested=1 n_eff=1 produced_slots=15 verify_slots=1 status=drafted ids=<15 csv> probs=<15 csv> why=-
Status words are lowercase: none, drafted, refused, abandoned, parked. A run that drafts prints status=drafted, not
"Drafted". ids and probs carry fifteen comma-separated values only for a drafted run, and "-" otherwise. why is "-"
or a token such as cur_pos_below_block. The why token rewrites every byte outside printable non-space ASCII, i.e.
everything outside 0x21..0x7E, as an underscore, which includes the space, tab, newline and every non-ASCII byte
(nc_dflash2_probe_report.hpp:455-467). That is why the line always splits into exactly nine fields.
The line carries NO mapped-mode field. That is deliberate and fixed, so the mode is read from the step result
(Dflash2DraftStepResult::mapped_mode, copied from the request at nc_dflash2_draft_step.hpp 1236) and from the staging
path actually taken, i.e. that the plan declared seq/probs device-local and the probe copied 64 and 60 bytes back into
its own staging vectors (nc_engine.cu 4242-4258). Read those two facts from the engine side or the code path, and say
in the report that the mode is not on the DPROBE line. Do not infer the mode from the line.
Also record, beside the line: the JSON member "dflash2_probe" from the response body, the load lines (budget line,
per-card experts), and the memory sample.
Gates:
  status=drafted with 15 ids and 15 probs   the device-local path worked end to end
  status=refused                             read the why token; host_mapped_alias here would mean the
                                             device-state flag never reached the plan, which is a finding
  status=parked                              exit 1, session poisoned: stop and restart, never retry in place
  HTTP 200 with the drafted result            a drafted probe must not turn the request into a failure
A second drafted probe in the same session is NOT planned: a drafted result leaves the ring DraftDirty and a failed
draft poisons it. One result per process start.
4.4 Stop with the same pidfile script, then verify as in section 2.5.

===============================================================
5. LEG D: quality determinism, only if time and venue allow
===============================================================
Claim stated as an argument claim, which is what it is: nc_tf_probe's own CLI accepts neither new flag. Its source
engine/src/nemochonk/hip/nc_tf_probe.cu carries 0 occurrences of --host-experts-gb and 1 of tensorfold-weights, and
that one is a comment saying the flag does not exist here. The BUILT probe binary does carry both strings from the
shared core (--host-experts-gb 6 times, the device-state flag once, dflash2-multi-gpu twice), and it rejects them as
arguments, which was measured on 2026-12-28:
  out/window_binaries_20261228/hip_gfx906_build_probe/nc_tf_probe --host-experts-gb 24                        -> exit 2
  out/window_binaries_20261228/hip_gfx906_build_probe/nc_tf_probe --dflash2-draft-probe-device-state         -> exit 2
  out/window_binaries_20261228/hip_gfx906_build_probe/nc_tf_probe --tensorfold-weights /x                    -> exit 2
each printing "nc_tf_probe: unknown argument ..." plus usage. So Leg D measures the engine as it always was and cannot
validate the two commits. If the window has no room, record that it was skipped and why.
Shape, from the previous runbook section 8: the same Q4 pack against itself with --same-config, determinism only,
no G4 bars. Reference manifest out/quality_gate_reference_20261227/chunks.json, 46.1 KB,
sha256 2b7c288edaf807feaf99e9acafbe2e0bf216c22511e0860f8371403fe4e933fd, 8 chunks of 1024 ids (512 prompt, 512 scored).

The probe binary must be named explicitly. The tool's default is out/window_binaries_20261227/hip_gfx906_build/
nc_tf_probe, pinned to sha 42e44e72, so a command that omits --probe-bin silently scores with the OLD binary while this
window's engine is the new one. Use this window's probe and allow it by name:
  PROBE=out/window_binaries_20261228/hip_gfx906_build_probe/nc_tf_probe
  sha256sum $PROBE     # 9394aa22567ad9952a2bbadca74a60c396608e06ab40d3009f9fe0b57ae5869c, 4,404,544 B
  python3 tools/nemochonk_quality_gate.py --run --dry-run \
    --manifest out/quality_gate_reference_20261227/chunks.json \
    --probe-bin $PROBE --allow-other-probe \
    --gpu-ids 0,1 --cpu-threads 7 --out out/nemochonk_window_20261228/legD_arm1
  ... then the same without --dry-run, and once more with --out out/nemochonk_window_20261228/legD_arm2
  python3 tools/nemochonk_quality_gate.py --compare --same-config \
    --manifest out/quality_gate_reference_20261227/chunks.json \
    --ref-dir out/nemochonk_window_20261228/legD_arm1 --run-dir out/nemochonk_window_20261228/legD_arm2 \
    --json-out out/nemochonk_window_20261228/legD_compare.json
Directory conventions, because they differ per mode and a swapped value lands the arm in a timestamped default
(quality_gate.py:944): --run writes to --out (default out/quality_gate_run_<stamp>), while --ref-dir and --run-dir
belong to --compare. --allow-other-probe is required, or the run stops with "sha256 ... is not the pinned ..."
(:441). --same-config applies only to --compare.
Gates that apply: G0-COVERAGE, G0-SHAPE, G1-IDENTITY (byte-identical tf.bin between the arms, rule 55), G2-NAN.
G4-PPL, G4-KL-MEAN, G4-KL-P99 and G4-TOP1 do not apply to a same-config comparison. There is no G3.
nc_tf_probe is built by the hip route, not the standalone route (engine/src/nemochonk/hip/CMakeLists.txt:141): a
separate configure of -S engine/src/nemochonk/hip with -DNC_HIP_ARCH=gfx906 produces nc_tf_probe, and in that
directory the engine is named strata-nemochonk-pr while strata-nemochonk is the ncx runtime and must never be
launched. This window's probe was built that way (out/window_binaries_20261228/build_probe_hip_gfx906.sh,
BUILD_EXIT=0, WALL_S=39).

===============================================================
6. CLOSE-OUT (the window is not finished before every line here passes)
===============================================================
0  The evidence directory must exist before the first leg, or curl -o fails and a leg records nothing:
     mkdir -p out/nemochonk_window_20261228
   Create it at window open, in the same step as the lock file (section 1.6), and list it in the record.
   Then copy each leg's artefacts out of the shared paths as soon as the leg ends, before the next boot starts:
     cp run/nemochonk-probe-8010.preflight.txt out/nemochonk_window_20261228/preflight_legB.txt
     cp run/nemochonk-probe-8010.log          out/nemochonk_window_20261228/elog_legB.log
   Both live paths are rewritten by the next boot, so a copy taken at close-out captures only the last leg. On
   2026-12-28 the Leg B preflight was written and then overwritten by the next boot; the log was overwritten across
   legs. The Leg C boot's preflight and log are all that survive, and Leg B's only in quoted excerpts.
0b At close, copy the lock file into the evidence directory before clearing it:
     cp /mnt/srcds/Strata/run/gfx906-window-owner.lock out/nemochonk_window_20261228/lock_closed.txt
   The cleared file cannot prove what the window declared, and the p2p_active line is the one the next lane reads.
1  Stop every engine with the pidfile script only. No pkill -f, no pgrep -f, no stop-prod.sh, no stop-all.sh.
   The pgrep -f ban includes read-only checks, not just kills: the pattern sits in the checking command's own cmdline,
   so "pgrep -f strata-nemochonk" matches itself and reports a live engine that is not there. Use the pid files, ss,
   and /proc/<pid>/exe, all of which name a pid rather than a pattern.
2  8010 free: ss -H -ltn 'sport = :8010' prints nothing. The pid file is gone.
3  Cards released: card2 and card3 each about 10 MiB.
4  8009 health ok AND one real completion HTTP 200 with non-empty text, body inspected (section 1.4 again).
   Prod untouched: no prod config, no prod binary, no prod default changed, no prod restart by this window.
5  Lock file cleared to a plain free state, owner=none, and the release announced to both lanes.
6  Memory recorded per leg: VmHWM, min MemAvailable, max swap used, per-card max VRAM, and the load report lines.
7  Evidence directory out/nemochonk_window_20261228/ (created at window open, item 0) holds the preflight file;
   the engine sha fbb6f6b2 from all three build dirs with the fresh-tree comparison; the probe sha
   9394aa22567ad9952a2bbadca74a60c396608e06ab40d3009f9fe0b57ae5869c; the ldd output; the load and budget lines; the
   DPROBE line verbatim; the "dflash2_probe" JSON member; records.json per leg; the per-leg memory blocks;
   legD_arm1/, legD_arm2/ and legD_compare.json if Leg D ran; the stop-script output; and the Qwen4 post-check.
8  Report written, then Oracle review of the report before any follow-up work is planned (rule 24). No promotion.
9  If card2 resets during the window: stop the window, record the kernel lines and the time, and report the reset as
   the outcome. Do not retry on the same boot.

===============================================================
7. WHAT THIS WINDOW CANNOT VERIFY (state it, do not imply it)
===============================================================
Even if every leg passes, these stay open, because one window is not what measures them.
Host RAM budget, design section 7.4:
  streamed versus resident parity: the same expert read from the GGUF and read from the arena giving bit-identical
    results on the GPU. Leg B shows a streamed reply is coherent, not that it is identical.
  the forced cold stage on HIP, where nc_tc_ok is false: that it is allocated, used and sufficient.
  promotion and later eviction of an overflow expert: the full promote, evict, re-promote cycle.
  an end-to-end reply under a small cap together with its RSS, VRAM and swap figures: partly covered if Leg B runs,
    still one model on one day.
  default parity: a run without the flag, byte for byte against the previous build's output for the same prompt and
    seed. The default path is defended by host tests only until that comparison exists.
Option A probe:
  that the real selector wrote a real device buffer of 64 and 60 bytes and that the D2H copy-back landed in the
    staging array. Leg C is the first run that can show it; one drafted line is evidence, not a proof for every prompt.
  the two-card tap copy between two Radeon VIIs, and whether the pair exposes peer access (read from the boot lines).
  the runtime tf.bin layout for the quality tool, if Leg D runs at all.
  anything about other cards or other ROCm versions: this is gfx906 on the 6.1.0 userspace, nothing more.
And one thing that is not a code question: whether card2 can be trusted for two-card work. That is decided by the
operator's reboot and by the kernel log staying quiet, not by a passing leg.

===============================================================
8. FLAG-NAME AND WORDING NOTES FOUND WHILE WRITING THIS
===============================================================
1  --host-experts-gb F is correct, takes a value, unit GiB, allowed values -1 or > 0. Verified in --help, in
   nc_main.cpp:908 (parse) and nc_main.cpp:1046-1052 (value rule, exit 2).
2  --dflash2-draft-probe-device-state is correct and takes NO value (nc_main.cpp:983). Verified in --help.
   It is not called --dflash2-probe-device-state.
3  The DPROBE status token is lowercase drafted, not "Drafted". Grammar pinned at nc_dflash2_probe_report.hpp:494-500,
   names at :96-105.
4  The budget line's arena field formats the summed host_arena_bytes, so expect about 23.88 GiB where the design
   record's example prints 24.00 GiB. Every other field matches the formatter exactly.
5  Earlier notes carried a wrong Qwen4 session id; the correct one is ses_d52ddaec5ffeyPsu0SzOGtveuy.
6  The budget formatter lives in engine/include/strata/nemochonk/nc_host_expert_budget.hpp, not under engine/src.
   Same for nc_dflash2_probe_report.hpp: it is engine/include, though one design line cites engine/src.
7  Corrected citations, checked on this tree: the --elastic refusal is nc_engine.cu:1229, not 1198-1200; the tap
   gate's peer refusal is nc_dflash2_taps.hpp:168-171; the why-token rewrite is nc_dflash2_probe_report.hpp:455-467
   and it covers every byte outside 0x21..0x7E, spaces included.
8  quality_gate.py pins the probe to out/window_binaries_20261227/hip_gfx906_build/nc_tf_probe, sha 42e44e72, so
   --probe-bin and --allow-other-probe are both required to score with this window's probe 9394aa22. --run writes to
   --out; --ref-dir and --run-dir belong to --compare. Getting that wrong writes an arm into a timestamped default
   directory and compares nothing.
9  The 24 GiB arena cannot run beside Qwen4 at its present 24.4 GiB RSS: 24 + 2 leaves about 2.8 GiB, under the 8 GiB
   abort floor. The gate therefore stands at 35 GiB for that leg and at 24 GiB for the 12 GiB leg, and the legs run in
   that order reversed: 12 GiB first.

===============================================================
9. AFTER ACTION 2 AND FIXED-BUILD EXPECTATIONS (2026-12-28, no window run on the fix yet)
===============================================================

State: the zero-fit fix is committed at HEAD 0f2ab28ef1 ("[Engine] fix --host-experts-gb zero-fit refusal to compare
cap with one expert"). Nothing below was measured on hardware: it is what the code path now does, read from the
source. Treat every expectation here as a prediction to be checked against the printed line, exactly as section 2.2
says.

2026-12-28 15:15 operator waiver: card2 GPU reset at 15:10:15 (qcm fence wait loop timeout expired, Source 4, BACO
reset recovered, device resumed, temp 41 C, RAS 0/0, resets_this_boot=1, cards idle 10,952,704 B each) was explicitly
WAIVED by the operator for the fixed-build window on this boot. The window record must declare this waiver and the
reset line count; any new reset during the window still stops the window per section 6 item 9.
Fixed build provenance: the fixed build must come from commit 0f2ab28ef1. The fresh-tree sha proof is being executed
in out/window_binaries_20261228_fix and out/sha_proof_20261228; record both shas before the first boot.

9.1 The fix rule
  The refusal now fires only when the cap is smaller than the model's SMALLEST expert: host_min_eb_all is computed
  once before the GPU loop, so the verdict no longer depends on which card loads first. remaining() feeds the planner
  only. A GPU or a layer whose remainder is exhausted plans an all-sentinel plan with arena_bytes 0 and streams its
  experts by cold pread, instead of refusing the boot.
  What did NOT change: the cap is still spent in load order, hottest-first, and GPU0 still takes the first share of
  it. The fix removes the load error; it does not rebalance the cards or spread the cap evenly.

9.2 Leg B at 12 GiB on 2 GPUs, what to expect now
  GPU0 fills hottest-first until the 12 GiB is exhausted. GPU1 then has an exhausted remainder, so its host layers plan
  zero resident host experts: GPU1 holds no host expert arena at all and streams every one of its host experts from
  disk on every forward.
  The report line then prints streamed N > 0, where N is GPU1's WHOLE host-only share, not the ~3816 the old
  arithmetic predicted. Do not predict N: read it from the placement line and record it as the day's figure.
  Gates, and what they mean at this cap:
    streamed > 0                   is now the expected result and the point of the leg, not a surprise
    HTTP 200 and a coherent reply  must still pass, on a prompt that reaches GPU1's streamed experts
    no pread error, no poison, no NaN in the log
  Speed: a GPU with zero residents pays one synchronous pread per expert per layer per token, and its prefill reads in
  ceil(distinct experts / cslots) batches. Expect it to be very SLOW: minutes for a short reply where a resident leg
  took seconds. A slow leg is NOT a gate failure. Record the wall time, the token count and the per-request timing, and
  label the number with the cap and "GPU1 fully streaming", so no later reader compares it with a resident run's
  throughput.
  Memory: it should stay under the cap, because GPU1 maps no arena. Record the per-leg memory block as usual, and say
  which card held the arena.

9.3 Leg B boot, unchanged
  NC_PROBE=0 NC_CTX=393216 NC_MEMAVAIL_MIN_MIB=24576 \
  NC_BIN=<fixed build>/strata-nemochonk \
  NC_EXTRA_ARGS="--host-experts-gb 12" journal/start_dflash2_probe_window_20261227.sh
  The four values are unchanged. NC_BIN must be the FIXED build (out/window_binaries_20261228_fix, commit 0f2ab28ef1),
  not out/window_binaries_20261228: that is the pre-fix binary fbb6f6b2, so a boot from it proves nothing about the
  fix. Run the sha proof of section 1.7 on the new bytes and record the sha before the first boot.

9.4 Leg C at 12 GiB, what to expect now
  The 12 GiB cap with --dflash2-draft-probe-device-state is now expected to reach readiness, because GPU1 streams
  instead of refusing at load. Expect a DPROBE line with the lowercase token drafted.
  The probe request is small (16 rows, one request), so it should be the cheapest thing in the window. If it is too
  slow to reach readiness anyway, record what happened and stop the leg. Do not lower the cap to make it faster: the
  cap is part of the finding, and a smaller cap moves the same streaming cost to the same card.

9.5 Leg A at 24 GiB, unchanged
  The gate remains 35,840 MiB and is still expected to refuse beside Qwen4 at about 27-28 GiB MemAvailable. That
  refusal is legitimate and is recorded as the leg's result; the fix changes nothing about host RAM arithmetic.

9.6 Known interaction to record in the report
  Under streaming, every streamed expert increments cpu_expert_misses, and that counter sets mtp_eff_depth 0, which
  disables MTP drafting for the run. A fully streaming GPU therefore measures the engine without MTP, and its
  throughput is not comparable with a resident run's at the same cap.
  The audit of the zero-resident GPU path found no correctness defect: no use of an empty arena, no uninitialised plan,
  no size-zero allocation. Pre-existing risks are unchanged and stay open: promotion failure slot release
  (nc_engine.cu:3492-3498), the thread bad_alloc catch (:2431-2445), and the host_file_streams counter never being
  printed.
  Say all three in the next report; a clean boot does not retire them.

9.7 Window procedure carried over from 2026-12-28, still required and unchanged
    copy each leg's preflight and log into the evidence directory the moment the leg ends
    snapshot the lock file contents into the evidence directory at close
    run the fresh-tree sha proof, or declare it skipped in the record
    no pgrep -f of any kind, read-only included

10. AMENDMENT 2026-12-28 17:20: THE STREAMED-EXPERT COLD STAGE DROPPED TOKENS ON gfx906, AND THE REGIME TOOL CRASHED
  Written AFTER ACTION 3 (leg B, window 20261228-nemochonk-fixed-budget-probe). Read this before reading leg B's
  reply as a parity result: the reply is coherent, but the code that produced it dropped tokens during prefill.

10.1 What leg B actually ran
  Evidence directory out/nemochonk_window_20261228_fix/ (legB_RESULT.txt, legB_regime_stdout.log, elog_legB*.log,
  legB_memory.txt). Build a05adf4d, cap 12 GiB, ctx 393216, 2x Radeon VII, ctx as recorded. The budget line printed
  "streamed 5586 experts (17.39 GiB)", so the cold stage carried a large part of the experts that leg used.

10.2 The defect the audit found in that build (both fixed now)
  Group size: the cold path took 64 tokens per group from the mxfp4 SHAPE alone (nc_engine.cu:3350) and passed the
  same shape test as use_tc (:3416). On HIP nc_tc_ok() is false and the dispatch forces use_tc=false, so the non-TC
  kernels got groups of up to 64. w1 holds its token ids in __shared__ int32_t s_toks[8], so it wrote up to 56 ints
  past that array; w2 has no shared token array and reads group_tok_ids directly, so it only drops tokens. Both
  accumulate m < 8, so tokens 8..63 of every streamed group were silently dropped. Prefill was the exposed path;
  decode builds 1-token groups and was not affected.
  Sampler: tools/nemochonk_benchmark_regime.py:863 assigned the result of Thread.start() (None) to the sampler, so
  sampler.stop() raised AttributeError on every cycle. That is the crash leg B reported at 15:37:11, and it was a
  tool bug, not evidence about the engine.

10.3 The fix, in one line each
  engine/include/strata/nemochonk/nc_grouped_tokens.hpp (new, CUDA-free): nc_plan_mxfp4_grouped(tc_shape, tc_ok)
  returns {max_tokens, use_tc} as one decision, 64/true only when both hold, else 8/false.
  nc_engine.cu:3353-3356 and :3422 take the cap and the flag from that one value, gated on nc_tc_ok(g.sm_version).
  nc_kernels.cu:4008 and :4100 clamp cnt to 8 in the non-TC grouped kernels, so a future caller cannot write past
  s_toks[8]. Numerics for valid groups are untouched; the unset path is unchanged on HIP (8/false before and after).
  tools/nemochonk_benchmark_regime.py: construct the sampler, then start it, and stop it in a finally block.

10.4 What this means for leg B's numbers
  Do not cite leg B's 3.04 tok/s generation or its reply as a correctness reference. They were produced by a build
  that dropped streamed-prefill tokens. The load lines, the budget line, the memory block, the reset lines and the
  MTP-off observation stand: those are not produced by the expert math.
  Reproof on hardware is still owed: a prefill long enough to build groups wider than 8 on the streaming GPU, then
  pread and memory lines, then a reply. Nothing was measured in this lane (no GPU boot, no prod calls).

10.5 Validation, this amendment (no GPU boot)
  Host: out/coldstage_fix_host_20261228/build_engine, 696 targets, 0 errors, ctest 310/310 pass, 5 skipped (same as
  baseline), test_host_expert_budget 17 cases OK.
  gfx906 standalone: out/coldstage_fix_gfx906_20261228, runbook flags, 61/61 targets, 0 errors, sha256
  2a52a769b2d724f33fcf926f8e09588a9a0105709ec5e720e5f130b425aae6e2 for strata-nemochonk, d2e37606... for
  nc_unit_test, ldd under the production library path resolves amdhip64.so.6 and hipblas.so.2 to rocm-6.1.0 and
  rocblas.so.4 to the xnack tree.
  pytest: the two touched files 96 pass; prefill_wiring keeps its one pre-existing failure (nc_main.cpp untouched).
  The new tests fail on the unfixed source with the exact audit messages, and pass on the fix.

10.6 Still open, unchanged by this amendment
  Everything in 9.6, plus: the cost of 8-token streamed prefill groups on HIP is unmeasured (more launches, same
  total work), and nc_unit_test cannot reach its own host-budget or grouped-token blocks on this box because of a
  pre-existing rocBLAS teardown abort after the GDP parity lines.

===============================================================
11. RETRY WITH COLD-STAGE FIX, 2026-12-28 (no window open yet; card2 decision pending operator)
===============================================================

Provenance, so no leg runs on unaccounted bytes:
  source commit  06278c7cf7 "[Engine] fix gfx906 cold-stage grouped token cap and regime sampler"
  engine         out/window_binaries_20261228_coldfix/standalone_gfx906_build/strata-nemochonk
                 sha256 2a52a769b2d724f33fcf926f8e09588a9a0105709ec5e720e5f130b425aae6e2, fresh-tree proof
                 identical in out/sha_proof_20261228_coldfix/standalone
  probe          out/window_binaries_20261228_coldfix/hip_gfx906_build_probe/nc_tf_probe
                 sha256 17a5c8ee5820a5affef905acd3692d482b94eac66f31e6ec06f2d917aa974af8
  The fix is approved (Oracle, 17:21; section 10.5 carries only the validation lines). This build is newer than
  0f2ab28ef1; do not boot the 0f2ab28ef1 binary.

Operator-selected safety settings for this retry, applied without touching the measuring regime. BOTH were chosen,
  not one:
  1 GiB reserve per card: the start script now defaults NC_VRAM_RESERVE_GB=1.0 and passes --vram-reserve-gb 1.0, so
    every card keeps about 1 GiB back from expert placement (the engine default is 0.375 GiB, nc_engine.hpp:41).
  Headroom gate, new, post-load and before the first request: read mem_info_vram_total and mem_info_vram_used for
    card2 and card3, fail the leg if total-used < 512 MiB on either card, and write per-card
    total/used/headroom into the preflight file as vram_headroom_postload=. Command, inside the start script:
      headroom_fail=0
      for c in $CARDS; do
        total=$(vram_total_mib "$c"); used=$(vram_used_mib "$c"); headroom=$((total - used))
        if [ "$headroom" -lt "$VRAM_HEADROOM_MIN_MIB" ]; then headroom_fail=1; fi
      done
      if [ "$headroom_fail" -ne 0 ]; then kill "$PID" 2>/dev/null || true; exit 1; fi
    with NC_VRAM_HEADROOM_MIN_MIB default 512. The gate also fails when a card's total/used cannot be read, and the
    per-card total/used/headroom is written to the preflight file either way, so a failed gate still leaves a record.
  IRQ core kept free: irq 82 (card2 amdgpu) sits on effective CPU3, and the stratum-irq-affinity policy pins amdgpu
    IRQs to 3,5,7,9,11,13,15. The engine is now pinned to CPUs 0-2,4-7 instead of 0-7, which leaves CPU3 unused by
    the engine while still giving it 7 CPUs for --cpu-threads 7. Default NC_CPUSET=0-2,4-7; the launch line reads
      taskset -c 0-2,4-7 <bin> ... --cpu-threads 7
  Regime unchanged (rules 45 and 46): ctx 393216, --cpu-threads 7, --promote 3, temperature 0, seed 1,
    reasoning-effort none, stream, 3 cycles of 120k infill -> 2000 tg, no reset between cycles. No engine flag that
    defines the regime was touched; only the reserve value, the CPU mask and the new headroom gate were added.

Open investigation, recorded as open: the operator suspects an application bug rather than the card for the two
  latest hangs (Glimmer 15:10:15 and ours at 15:37:11). One of them is already explained as a tool bug, the regime
  sampler crash at nemochonk_benchmark_regime.py:863 (section 10.2), which is fixed. Whether the card or the app
  caused the hangs is NOT decided, so the window must record the reset lines as evidence rather than assume a
  known card fault.

Not yet decided by the operator, and stated plainly so no leg starts on an assumption: whether card2 needs a host
  reboot, or whether the 15:10:15 reset is waived as it was for the earlier window. Until that decision is recorded,
  no leg of this retry may boot. The window record must carry either the reboot proof of section 1.1 or a declared
  waiver with its reset line count.

===============================================================
12. FIXED TOTAL HOST RESERVATION, 2026-12-28
===============================================================

Why the arena cap was not enough. Leg B r2 ran with --host-experts-gb 12 and the budget line printed an arena of
12.00 GiB, yet the engine reached VmHWM 14.49 GiB: 2.49 GiB above the arena, from the token embedding (816 MiB,
computed from the GGUF tensor shape, not measured in retry2), staging buffers and transients. The arena flag bounds
only the expert arena, not the process. On the same box Qwen4 sits at VmHWM 24.18 GiB, and the agent host bun spiked
to VmHWM 18.12 GiB at RSS 6.12 GiB. The 6.1 GiB of shmem is Qwen4's /dev/zero MAP_SHARED, 35 mappings totalling
6198 MiB summed from /proc/65791/maps (brainfile.txt:10729-10732), not our arena, which is anonymous. So an arena cap
cannot promise a fixed host budget; the operator ordered a FIXED total host RAM reservation for the NemoChonk engine,
as q38fn already has.

Reference, q38fn: /mnt/srcds/Strata/launch-prod-arena54.sh:125,128 runs the server under
  systemd-run --user --scope -p MemoryMin=53G -p MemoryMax=56G -p MemorySwapMax=4G
with STRATA_MEMORY_LIMIT_MIB=55296 in the environment. Its --memory-limit-mib only exports a smaller available figure
to the engine; the hard bound is the systemd scope. That is the pattern copied here.

What the start script now does (journal/start_dflash2_probe_window_20261227.sh):
  env defaults   NC_MEMORY_MAX_GB=12, NC_MEMORY_MIN_GB=12, NC_MEMORY_SWAP_MAX_GB=0
  launch line    systemd-run --user --scope -p MemoryMax=12G -p MemoryMin=12G -p MemorySwapMax=0G \
                   taskset -c 0-2,4-7 <bin> <flags>
  recorded in    the preflight file as memory_max_gb=, memory_min_gb=, memory_swap_max_gb=, host_total_gb=,
                 and echoed on start as "memory scope MemoryMax=..G MemoryMin=..G MemorySwapMax=..G"
  MemoryMax      the hard fixed reservation: 12 GiB total for the whole engine process, independent of what the model
                 needs. Exceeding it is an OOM kill inside the scope, not a slow drift into swap.
  MemoryMin      the same 12 GiB, so the scope is protected from reclaim pressure while it runs.
  MemorySwapMax  0G: the scope may not swap at all, so a memory overrun fails loudly instead of hiding in swap.
  --host-total-gb  optional engine-side flag from the other lane, passed only when NC_HOST_TOTAL_GB is set; it plans
                 the arena down to fit the same cap, so the engine and the scope agree on one number.
                 NOT yet committed and NOT in any built binary at HEAD 977afc3eb7: do not set NC_HOST_TOTAL_GB until a
                 binary carrying the flag is built and sha-pinned, or the engine rejects the unknown flag at startup.
  Unchanged: all other flags, gates, VRAM reserve, headroom gate, CPU mask, and the measuring regime.

Verified on this box before any boot (systemd 259, user uid 1000):
  systemd-run --user --scope -p MemoryMax=12G -p MemoryMin=12G -p MemorySwapMax=0G true   -> exit 0
  a probe inside the scope read memory.max=12884901888 (12 GiB), memory.min=12884901888, memory.swap.max=0, and its
  /proc/<pid>/cgroup pointed at .../run-<pid>-i<id>.scope. systemd-run --scope execs the payload in place, so the
  pid written to the pidfile is the engine pid and stays inside the scope.

Must be verified live in the next window, before the first request. Exact commands and expected values:
  cat /proc/<pid>/cgroup
    -> ends in .scope (a run-<pid>-i<id>.scope path), not a plain session scope
  CG=$(cut -d: -f3 /proc/<pid>/cgroup)
  cat /sys/fs/cgroup$CG/memory.max        -> 12884901888
  cat /sys/fs/cgroup$CG/memory.min        -> 12884901888
  cat /sys/fs/cgroup$CG/memory.swap.max   -> 0
  The leg record must include this output verbatim. A missing scope or a memory.max of "max" is a failed preflight,
  not a note.

12.1 Engine side: --host-total-gb (new opt-in flag, 2026-12-28)
  The systemd scope in section 12 is the hard outer bound; --host-total-gb is the engine-side plan that makes
  the engine's own host allocations fit the same number, so the scope does not have to OOM-kill the process.
  It is a FIXED cap on the engine's total planned host memory, independent of model shape:
    arena cap = min(--host-experts-gb if set, max(0, F*GiB - planned non-arena host bytes))
  Planned non-arena = fixed slack 256 MiB (glibc arenas, thread stacks, page tables, small temporaries) +
  token embedding (GGUF TensorInfo size, 816 MiB in leg B r2) + pinned embedding stage + streams bridge +
  per-GPU pinned routing buffers + promotion ring + cold stage + peer pinned buffers + 16*max_eb_total
  load-time expert staging. Host KV and dense weights are device-only on this engine and are excluded.
  Each host allocation charges the total ledger before allocating and refuses with a named error if it would
  exceed the cap; the arena is derived at the planning point before the GPU loop that allocates it.
  --host-experts-gb is unchanged; if both are set the smaller arena cap wins; if only --host-total-gb is set
  it alone derives the arena. Unset (-1) is byte-identical to today.
  Report line: the existing "[nc] Host expert budget: ..." line gains " | total X.XX / Y.XX GiB" (planned
  total / total cap) only when a total cap is set.
  Code: nc_engine.hpp:44; nc_main.cpp help + parse :923-933 + check :1069-1077; nc_engine.cu total ledger
  :2277-2320, init+slack :4546-4551, charges :4841/:4848/:4975-4976/:5078/:5365/:5461/:5658, planning point
  :5732-5741, refusal :5821-5824, report :5980; header nc_host_expert_budget.hpp:196-295.
  Validation (no GPU boot): host build out/host_total_cap_host_20261228/build_engine 720 targets 0 errors,
  test_host_expert_budget 22 cases OK, ctest 310/310 pass 5 skipped; pytest 42 + 64 passed; gfx906 standalone
  out/host_total_cap_gfx906_20261228 built with the runbook flags: 61/61 targets, 0 errors; strata-nemochonk
  sha256 4804b4b489bd7cb011a7af126c5aa8dc52f0bddd890a6f543e8612aa7add8732, nc_unit_test
  e55a4ef1b111ca1094a68e780b0dd611a3e49377b1f1e231853baf9234e2b88e; ldd under the production library path
  resolves amdhip64.so.6 and hipblas.so.2 to rocm-6.1.0 and rocblas.so.4 to the xnack tree. Still owed: a live
  leg with --host-total-gb and the scope together, reading VmHWM and the scope's memory.peak against the cap.

===============================================================
13. SCOPED RESERVATION MEASURED GAP AND 22 GiB OPERATOR SETTING, 2026-12-28
===============================================================

13.1 What the 12 GiB scope and the 12 GiB plan did in window 20261228-nemochonk-fixedtotalram-coexist
  First leg, scope MemoryMax=12G MemoryMin=12G MemorySwapMax=0 with engine --host-total-gb 12: OOM-killed
  DURING LOAD at 21:58:56, constraint=CONSTRAINT_MEMCG, anon-rss 12,534,764 kB, scope memory peak 12G
  (out/nemochonk_window_20261228_fixedtotalram_coexist/legB_oom_journal.txt). No request was ever served.
  Diagnostic boot, scope 14G and engine --host-total-gb 12: loaded in 51.83 s and printed
  "... | total 12.00 / 12.00 GiB", i.e. the planner believed it sat exactly on its ceiling.
  Measured against that plan: engine VmHWM 12.55 GiB at load end and anon 12.88 GiB under prefill, so
  0.55-0.88 GiB of anon lives outside the 12.00 GiB plan.
  Attribution, from out/nemochonk_window_20261228_fixedtotalram_coexist/legB_gap_attribution.txt:
    arena 10.30 GiB and embedding 816 MiB match the plan exactly, so the ledger is honest about those two.
    About 597 MiB of anon sits outside the ledger: [heap] alone measured 440.6 MiB against the fixed
    256 MiB slack term, plus thread stacks, page tables (VmPTE 27 MiB) and the smaller VMAs.
    Scope memory.current is NOT anon: at 14.00 GiB it was anon 12.88 + file 1.38 GiB (page cache the
    prefill generates by reading GGUF shards) + kernel 0.07, shmem 0. A scope charged against MemoryMax
    therefore includes reclaimable file cache, which is why a 12 GiB scope killed a process whose anon was
    still about 12.0-12.5 GiB, and why a scope equal to the plan leaves about 10.6 GiB of anon.

13.2 Recommendation, and the operator decision
  Two defensible settings: scope = plan + 1 GiB (13G for a 12 GiB plan), or keep the scope at 12G and lower
  the engine cap to 11. The first keeps the plan the operator asked for; the second keeps the scope.
  Operator directed 22 GiB for the rerun. New window 20261228-nemochonk-fixedtotalram-coexist22 opened
  22:23:14 with
    NC_MEMORY_MAX_GB=22 NC_MEMORY_MIN_GB=22 NC_MEMORY_SWAP_MAX_GB=0
    NC_HOST_TOTAL_GB=22 NC_EXTRA_ARGS='--host-experts-gb 22' NC_VRAM_RESERVE_GB=1.0 NC_CPUSET=0-2,4-7
  on a fresh boot (boot_id 46a22d97-a11e-4cd5-ae96-0560c36738d2, operator reboot 22:13:38), prod Qwen4 up at
  about 24.8 GiB RSS, MemAvailable 27,565 MiB at leg preboot and 27,305 MiB at preflight.
  Scope verification for this window, expected values: memory.max=23622320128 (22 * 1024^3), memory.min the
  same, memory.swap.max=0. Record the three reads and the cgroup path in the leg record.

13.3 The 22:08:09 event, and why it is not a memory finding
  During the 12 GiB window both cards stopped answering SMU at 22:08:09 ("Failed to send message 0x10/0x2d/
  0x3c, response 0xffffffff", "Failed to export SMU metrics table") and forward progress went to zero; the
  card2 gate fired at 22:08:16 on kernel lines 101 -> 279 and the leg was aborted. The operator attributed
  this to a forgotten GPU power profile, not to memory: MemAvailable was 16 GiB at the time and engine VmHWM
  12.8 GiB, nowhere near the host limit. The card2 profile now reads COMPUTE* (index 5) with
  power_dpm_force_performance_level=manual. Record it as a power-profile confound corrected, not as evidence
  about the reservation.

13.4 What stays approved and what the numbers mean
  The engine's --host-total-gb work stays approved as it is: its planned total is a LOWER BOUND (it charges
  arena, embedding, staging, CPU pool, checkpoints and a 256 MiB slack), and the 256 MiB slack term is
  documented as fixed even though the measured heap alone was 440.6 MiB. The systemd scope is the HARD bound.
  Do not read the plan as a promise that the process fits; read the scope as what enforces the fit. Until the
  excluded multi-GPU tap staging buffer is charged, or the slack is raised, size the scope by the rule in 14.2:
  recommend 2 GiB above the plan, the only gap measured working; 1 GiB is an estimated minimum, not a
  measurement.

===============================================================
14. WINDOW 20261228-nemochonk-fixedtotalram-coexist22 RESULT, EQUAL-NUMBERS RULE AND CTX REQUIREMENT, 2026-12-28
===============================================================

14.1 The 22 GiB scope with a 22 GiB engine plan: OOM-killed at load
  Run literally, as the operator specified (scope MemoryMax=22G MemoryMin=22G MemorySwapMax=0, engine
  --host-total-gb 22 --host-experts-gb 22), the engine died at 22:27:03, 42 s into boot, inside its own scope.
    kernel  oom-kill:constraint=CONSTRAINT_MEMCG, oom_memcg=.../run-p317497-i348331.scope
            Killed process 317497: anon-rss 22,983,636 kB, file-rss 43,768 kB, pgtables 46,768 kB
    charged 22,983,636 + 43,768 + 46,768 = 23,074,172 kB = 22.0052 GiB
    cap     memory.max 23,068,672 kB = 22.0000 GiB
  The process died when its CHARGED total crossed the cap by 5.5 MiB, while its anon alone was 21.92 GiB.
  No readiness line, no "[nc] Host expert budget:" line: it died inside load, before the ledger could report.
  Evidence: legB_RESULT_22gib_oom.txt, legB_oom_journal.txt, elog_legB22_oom.log.

14.2 The diagnostic that produced a number: 22 GiB scope, 20 GiB engine plan
  Declared deviation, recorded before the boot (legB_diag20_DECLARATION.txt): scope kept exactly at 22G/MemoryMin
  22G/swap 0, --host-experts-gb kept at 22, every gate kept; only --host-total-gb lowered 22 -> 20.
  Result at ctx 393216, measured:
    loaded           48.43 s
    budget line      "[nc] Host expert budget: 18.30 GiB | host-only 3339/8120 resident (10.39 GiB) | vram copies
                     2541/6216 (7.91 GiB, promotion source) | arena 18.30 GiB total | streamed 4781 experts
                     (14.88 GiB) | total 20.00 / 20.00 GiB"
    VmHWM            21,666,392 kB = 20.66 GiB, held flat across the whole cycle
    RssAnon          20.56 GiB          VmSwap 0 kB in every sample
    scope            cgroup ends .scope, memory.max/min 23622320128, memory.swap.max 0, memory.peak 23622320128
                     = 22.00 GiB exactly, memory.events max 248620 reclaim events, oom_kill 0
    reply            HTTP 200, finish=stop, "Sparrow" (legB_reply2.json)
  Working rule, now measured at two scales: THE ENGINE PLAN MUST SIT BELOW THE SCOPE, NEVER EQUAL TO IT.
    plan 20.00 GiB -> actual 20.66 GiB = 0.66 GiB over plan, and the previous window measured 0.55-0.88 GiB.
    Equal numbers fail at load (14.1). The only MEASURED working gap is 2 GiB, this leg: it held with oom_kill 0.
    That 2 GiB was fully used and not spare headroom: memory.peak reached 22.00 GiB exactly, made up of the
    0.66 GiB anon overrun plus about 1.34 GiB of scope file cache, which the scope reclaimed continuously
    instead of swapping the engine.
    1 GiB is an ESTIMATED arithmetic minimum, not a measurement: 0.88 GiB maximum anon gap observed plus about
    0.12 GiB for kernel and page tables. No 21G scope boot exists, so nothing here shows 1 GiB works.
    The overrun is the same two causes as section 13: the scope charges file cache and page tables the ledger
    does not plan, and the ledger's 256 MiB slack is smaller than the measured heap.
  Evidence: elog_legB_ctx393k.log, legB_diag20_scope.txt, legB_diag20_boot.log, legB_diag20_loadphase.txt.

14.3 The context requirement: 393216, and this is not negotiable
  Any leg booted through journal/start_dflash2_probe_window_20261227.sh without NC_CTX gets the launcher default
  --ctx 4096, and the regime's 120k-token block then fails before any prefill token is processed:
    "Prompt exceeds configured max_ctx"  HTTP 400  wall 0.175 s   (cycle 1/3, 525478 byte body)
  Only ONE boot in this window hit that: attempt 1 of the diag20 leg, launched without NC_CTX
  (legB_diag20_attempt1_WRONG_CTX.txt). For the record, the previous closed window
  20261228-nemochonk-fixedtotalram-coexist did NOT have this defect: its diagnostic boot reported max_ctx 393216 in
  legB_diag_boot.log and its regime opened "health: HTTP 200, max_ctx 393216", so that window's missing cycle is
  not explained by the context.
  Rule: every regime boot must carry NC_CTX=393216, because the launcher default is --ctx 4096 and the 120k-token
  block cannot run at 4096 at all. The runbook already forbids shrinking ctx to buy RAM (section 1.5); adding it
  back is restoring the regime, not changing it.

14.4 Why Leg B was aborted: the W4 floor, not the engine
  Aborted 22:41:38 on the standing W4 floor of 2048 MiB: avail_mib=2002. The memory sampler logged the floor
  being crossed before that (1797 MiB at 22:35:08, 1688 MiB at 22:38:40) and once more after the monitor's abort
  decision while the stop ran (1300 MiB at 22:43:39, the lowest seen), so the floor was crossed repeatedly and
  not once.
  The engine itself never moved: VmHWM 20.66 GiB flat, VmSwap 0 kB in every sample, inside its own 22 GiB scope.
  The pressure came from elsewhere on the box:
    Qwen4 prod        measured 24.89 GB decimal (23.7 GiB) VmRSS at preflight
    borg pid 169269   VmHWM 2,058,428 kB = 1.96 GiB (VmRSS 1.91 GiB) at 22:30:00, streaming the root
                      filesystem; exited by 22:53:06
    game              proven_ground_client.exe started 22:37:50; WHOLE TREE of 13 processes 4.26 GiB RSS at
                      22:51 and 4.48 GiB at 22:53, still climbing
    swap              peak 13,812 MiB at 22:43:29 (last sample 13,018 MiB at 22:44:04), all of it new growth
                      under borg and the game: 0 MiB at preflight
  Qwen4's own footprint did fall under that pressure: its VmRSS now reads 17,333,252 kB = 17.33 GB decimal
  (16.53 GiB), down from 24.89 GB decimal at preflight. Note the units: the tool-reported 24.9 -> 17.3 figures
  are decimal GB, so in binary GiB the fall is 23.7 -> 16.5.
  One correction to the game accounting, from the live process table: CrBrowserMain is NOT a separate term. Its
  pid 737674 has /proc/comm = CrBrowserMain but a cmdline of
  ".../game/x64/Ship/client/proven_ground_client.exe", i.e. it is the SAME game process under the Proton
  runtime, so counting it beside the game tree counts one process twice. The 4.26/4.48 GiB tree figures above
  already include it.
  Cards were never involved: card2 kernel lines stayed at the 104 baseline, 0 resets, 0 ring page0 timeouts,
  0 device-lost, both cards back to 10 MiB, swap 13 GiB used at close from borg and the game.

14.5 What this window settles, and what the next leg needs
  Settled: the fixed scope works as designed and protects the engine from reclaim (MemoryMin=22G kept it flat
  while MemAvailable swung between 1300 and 9800 MiB), and the plan-below-scope rule is measured.
  Not settled: nothing about the regime's throughput, because no cycle completed. Leg C and Leg A were not run:
  Leg C for the stop-on-gate rule, Leg A because its 35,840 MiB gate cannot clear (MemAvailable 26,134 MiB at
  close with Qwen4 up), a refusal by arithmetic.
  Arithmetic that decides the next leg: 20.7 GiB engine + 24.9 GB Qwen4 + 4.3-4.5 GiB game tree (borg having
  exited) is about 51 GiB of demand plus page cache on a 65.17 GiB box against a 2 GiB floor. It does not fit, and
  that is not a defect to tune away. The next leg needs the game closed and borg quiet, or a smaller Qwen4.
  Record whichever the operator chooses; do not silently relax the W4 floor to make a cycle fit.

===============================================================
15. 22:08 CARD FAILURE ANALYSIS: POWER PROFILE ATTRIBUTION UNVERIFIED, MONITORING GAPS, 2026-12-28
===============================================================

Read-only analysis after the window closed. Nothing here was measured by this lane on hardware; it is a
reading of logs already on disk, and it is recorded because section 13.3 stated an attribution that the
evidence cannot confirm or refute.
Note on 13.3, so it is not misread: "the operator attributed this to a forgotten GPU power profile" is the
OPERATOR'S STATEMENT, not an evidence finding. Section 15 explains why that attribution is unverified.

15.1 The power-profile attribution is unverified, and why
  The 12 GiB window's preflight never captured pp_power_profile_mode. Verified on disk: 0 occurrences of
  pp_power_profile_mode in out/nemochonk_window_20261228_fixedtotalram_coexist/preflight.txt. The first
  capture of that file in this sequence is out/nemochonk_window_20261228_fixedtotalram_coexist22/preflight.txt,
  taken on the boot AFTER the event, where it reads index 5 COMPUTE* (compute_starred=1) for both cards. So
  "the profile was wrong at 22:08" is an inference from later state, not a measurement at the time.
  What the clock state actually shows:
    the OD digest was 33b0ce1a at WINDOW OPEN and again on the POST-EVENT boot (preflight.txt:74,
    lock_at_close.txt:7, WEDGED_ENGINE_STATE.txt:33, and the same value in the coexist22 preflight taken
    after the event), so the curve did not move across the event or the reboot.
    CoreCtrl launched at 18:35:14, journal-confirmed: dbus-daemon logged "Activating service name=
    'org.corectrl.helper' requested by ... pid=74732 comm=corectrl". The profile write is dated by its
    file mtime, _manual_lowerdef.ccpro mtime 2026-12-28T18:35:54 (no journal line exists for the write
    itself, so the mtime is the citation, not a logged event). That is hours before the window and before
    every leg that served correctly. The write only rounded the card2 values, 1107 -> 1108 mV and
    1801 -> 1802 MHz, and left card3 unchanged.
  Conclusion: pp_power_profile_mode was never recorded before the event, so the profile at 22:08 is UNVERIFIED,
  not disproven. What is measured is that nothing about the card configuration differed between the legs that
  answered and the leg that failed. The attribution stays unverified, and 13.3 must not be cited as if the
  profile were shown to be wrong.

15.2 What the failure looked like, in order
  Both cards lost SMU in the same second, 22:08:09. One second LATER, at 22:08:10, both HDA functions
  04:00.1 and 09:00.1 failed, each with two lines: "Unable to change power state from D3hot to D0, device
  inaccessible" and "CORB reset timeout#2, CORBRP = 65535". No GPU-side fault preceded either: no VM_L2,
  gfxhub, mmhub, IH, ERREVENT, AER, page fault, ring timeout or RAS entry before 22:08:09.
  Driver resets appear only afterwards, card2 from 22:09:46 and card3 from 22:12:56, and the abort record
  shows the escalation at 22:13:36 on BOTH 0000:04:00.0 and 0000:09:00.0: "GPU reset begin!. Source: 1",
  "device lost from bus!", "GPU reset end with ret = -19", "GPU Recovery Failed: -19"
  (out/nemochonk_window_20261228_fixedtotalram_coexist/legB_ABORT_wedged.txt).
  Memory was not a factor: engine VmHWM 12.80 GiB, VmSwap 0, MemAvailable 16,096 MiB at the time, far above
  the 2 GiB floor.
  The same signature occurred once before, on boot -9 at 2026-12-27 19:53: identical simultaneous two-card
  SMU loss plus the same HDA line, with no reboot and no profile edit involved. A repeat with an unchanged
  configuration is what makes "the profile was wrong" hard to hold, though it does not refute it either.

15.3 Hypotheses, ranked, all three UNCONFIRMED STATIC ANALYSIS (per CONTRIBUTING.md)
  These are readings of logs and of the code path, not mechanism proofs. Each must be labelled "unconfirmed
  static analysis" if it is reused in a report, and none may be written up as the cause.
  1  GPU-initiated PCIe teardown: a card drops off the bus on its own, and the two HDA D3hot lines one second
     after the SMU loss fit a link-level event better than a power-management one.
  2  SMU firmware wedge after a max-clock / low-power spin. Same shape was seen in the 15:10 leg: sclk
     1799-1803 MHz across 12 samples (1799 in 10, 1803 in 2), busy=100, junction temperature falling. Its
     CLOSING samples read 38, 41, 42 and 45 W; that leg's PEAK was 223 W, so quote 38-45 W only as a
     closing-sample description and never as the leg's power level.
  3  PSU rail sag, which would explain both cards at once but has no measurement behind it here: no 12 V rail
     was sampled and no rail sensor exists in the recorded set.
  They are ordered by how well they fit the observed ordering, nothing more.

15.4 Monitoring changes required before the next window
  These are gaps this analysis found, not preferences:
    preflight must capture, per card, pp_power_profile_mode with the selected index, power1_cap,
    pwm1_enable, the CoreCtrl pid and the *.ccpro mtimes, plus AER correctable counts and current link
    speed. Without the profile line the next analysis repeats this blind spot.
    REUSE the existing per-card 2 s clock/fan sampler on every regime leg; do not build a new one. Exact
    path, which is in the GLIMMER WORKTREE and not in this repo:
      /mnt/srcds/Strata-wt-glimmer-opt-attn-packed/docs/bench-results/
        2026-12-27-gfx906-packed-softmax-state-across-four-lanes/real_clock_sampler_with_fan_curve.sh
    sha256 19e67d66dea2439cebd6c9c2cc053d20e7c024db169cfc3db34cf1e45e9d04b6, 1.7 KB. Two identical copies
    exist in ...-opt-attn-packed-selecta (same bench dir) and ...-opt-attn-packed-exp2
    (2026-12-27-gfx906-fold-heads-during-reduction-attention). Copy the file into the evidence directory and
    pin that sha in the window record before the first boot: a bench-results directory inside a worktree is
    not a stable home.
    Usage as the script prints it: <outfile> <interval_s> <duration_s|0=until-subject-exit> [subject-pid],
    so a 2 s interval per card is the reuse this runbook intends.
    gate separately on snd_hda_intel D3hot transitions and on the SMU-failure delta. The card2 kernel-line
    gate caught this event only because a storm followed; the HDA D3hot/CORB lines one second after SMU loss
    are the earlier and more specific signal.
    treat any "device lost from bus" as requiring a host reboot: the 22:09:37 KILL proved it, pid 962145
    survived SIGKILL with thread 983778 stuck in state D (msleep), unkillable from userspace. A pidfile stop
    script is not enough once the bus is gone.
