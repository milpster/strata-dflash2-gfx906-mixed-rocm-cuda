# E0-E2 pre-staged command blocks (the stall window's discriminators)

Provenance: the E0-E2 pre-staging lane (swift-1.5 on the local prod engine, session
ses_dc6e0a06bffeWIuE2ROG0FJCe6, 2026-12-03, pin 3a29ea6e). The lane wrote NO files by design
(the GLM-5.3 round's hard rule: local-prod lanes deliver in their final message; the
parent captures). This file is the parent's capture of that deliverable. The parent
re-verified the load-bearing cites on disk (the H1 spin + _mm_pause, the watchdog env
lines, yama=1, the #267 split, the PIPELINE gates, the a2 config keys, the config-env
override mechanism — the server.py lines 4525/4534-4535 are the MAIN tree's; the
worktree's are 4632/4641, same code).

W=bench/fault-va/out/e0-e2-2026-12-03 — pick/mkdir it yourself; the lane created nothing.

## BLOCKER: E0a cannot run as this user

| check | result |
|---|---|
| /proc/sys/kernel/yama/ptrace_scope | 1 (only ancestors ptraceable) |
| sudo -n -l | interactive authentication required |
| empirical attach test (non-descendant setsid sleep) | Could not attach ... check /proc/sys/kernel/yama/ptrace_scope ... ptrace: Inappropriate ioctl for device |
| engine's parent | serve/server.py (serve/server.py:1303 popen([exe,--serve,*args])) — not our shell |

The agent shell cannot gdb -p the engine. E0a needs the operator to either sudo -v in
that window, or sudo sysctl kernel.yama.ptrace_scope=0 (restore 1 after). E0c below is
the no-root fallback.

## E0a — the stall backtrace (needs root)

    cd /mnt/srcds/Strata
    EPID=$(jq -r .engine_pid run/trial-spill40-supervisor.json)   # diag_boot.sh:135 pattern
    sha256sum /proc/$EPID/exe          # expect 3a29ea6eb0f8f00fde5444b7bb0a79055c7848406e96cc4b6709d219610f9529 BEFORE the dump
    sudo timeout 180 gdb -q -p $EPID -batch \
      -ex "set pagination off" -ex "info threads" -ex "thread apply all bt" \
      > /mnt/srcds/Strata/bench/fault-va/out/$W/logs/e0-backtrace-$EPID.txt 2>&1

Symbolization: function-level, demangled, NO file:line (ELF not stripped, .symtab
present, zero .debug_* sections, nm -C 17981 symbols). Relevant frames all resolve:
stall_report, pl_diag_print, Verifier::release_gpu_waits, Verifier::diag_pipelined,
main. Read the dump as HIP, not CUDA: include/strata/hip_compat/cuda_runtime.h:45,66,125
map cudaEventQuery to hipEventQuery etc.; H1/H2 give hipEventQuery/hipStreamSynchronize/
hipGraphLaunch (or HSA below them); H3 gives condvar/futex + pool/PLE frames; H5 gives
strata:: decode symbols with no HIP frame. gdb pauses the whole process while attached —
keep it under ~30 s if the 45 s watchdog is armed.

## E0b — 1 Hz /proc CPU-time sampler (ready as written)

    cd /mnt/srcds/Strata
    EPID=$(jq -r .engine_pid run/trial-spill40-supervisor.json)
    while kill -0 "$EPID" 2>/dev/null; do
      awk -v t="$(date +%s.%N)" '{printf "%s cpu_s=%.2f state=%s threads=%s\n", t, ($14+$15)/100, $3, $20}' /proc/$EPID/stat
      sleep 1
    done | tee bench/fault-va/out/$W/logs/e0-cpu-$EPID.txt

Tested live: CLK_TCK=100; fields 14=utime, 15=stime, 3=state, 20=num_threads
(index-checked against /proc/1/stat). No existing harness covers CPU time
(run/stage1-proc-sampler.py reads VmRSS/VmHWM/VmSwap+meminfo+vram only; sep_clk_sampler.py
is clock/card only) — new.

READING CORRECTION (source-backed, load-bearing): the E0 row in the defect report says
a CUDA wait shows no CPU so /proc can only rule H5. For the exact site §7 bets on that
is wrong — src/core/verify.cpp:5426-5429 spins while ((q = cudaEventQuery(ev_commit_)) ==
cudaErrorNotReady) strata_cpu_pause(); and strata_cpu_pause() is _mm_pause() on x86
(include/strata/platform/cpu_relax.hpp:16) — pure userspace PAUSE, no syscall. So an H1
park at that site BURNS CPU and looks like H5 to E0b. CPU-busy implies H1-spin or H5;
CPU-idle implies H3/H2-device-side. Only E0a breaks the tie, so E0a is load-bearing,
not optional.

## E0c (the lane's addition) — no-root thread wait-dump

    for t in /proc/$EPID/task/*; do printf '%s ' ${t##*/}; cat $t/wchan; printf ' state='; awk '{print $3}' $t/stat; echo; done

Tested on a non-descendant pid (wchan=hrtimer_nanosleep state=S). /proc/<pid>/syscall =
Operation not permitted (dropped). state=R wchan=0 = userspace spin; state=S
wchan=futex_* = H3-style park; state=S wchan=amdgpu*/down* = device-side wait.

## E1 — the a2 re-run (watchdog 45 s, no IO grace)

Source verified at src/program/generate.cpp:17473-17478 (STRATA_WATCHDOG_S default 60;
STRATA_WATCHDOG_IO_S default 10x limit; IO_S=0 skips the #1407 file-tier grace).

THE DIFF MUST BE AN EDITED CONFIG COPY: serve/server.py:4525 env = dict(os.environ)
then :4534-4535 for k,v in (cfg.get("env") or {}).items(): env[str(k)] = str(v) —
config env OVERWRITES inherited env, so a diag_boot.sh K=V token cannot change
STRATA_WATCHDOG_S (a2 sets it to "900"). Keys the config does NOT set
(STRATA_WATCHDOG_IO_S, _PIPELINE_*, _SPEC_WATCH) do reach the engine as boot tokens.

| key | a2 now | E1 |
|---|---|---|
| env.STRATA_WATCHDOG_S | "900" | "45" |
| env.STRATA_WATCHDOG_IO_S | absent | "0" |
| log | .../logs/stage4-a2-engine.log | new path (else the a2 evidence is overwritten) |

    cd /mnt/srcds/Strata; W=bench/fault-va/out/e0-e2-2026-12-03; mkdir -p $W/configs $W/logs
    A2=bench/fault-va/out/helper-stage4-window-20261202/configs/stage4-a2.json   # sha256 60afd904... per logs/boot-STAGE4-A2.env
    jq '.env.STRATA_WATCHDOG_S="45" | .env.STRATA_WATCHDOG_IO_S="0"
        | .log="/mnt/srcds/Strata/'$W'/logs/e1-a2-engine.log" | ._ab9_arm="a2-e1"' "$A2" > $W/configs/stage4-a2-e1.json
    DIAG_W=$W bash bench/fault-va/out/diagnostic-2026-11-28/diag_boot.sh E1-A2 \
      $W/configs/stage4-a2-e1.json /mnt/srcds/Strata-wt-helper-ipc/run/stage4-pin \
      3a29ea6eb0f8f00fde5444b7bb0a79055c7848406e96cc4b6709d219610f9529
    DIAG_CONFIG=$W/configs/stage4-a2-e1.json bash bench/fault-va/out/diagnostic-2026-11-28/diag_leg.sh E1-A2 tg120k

tg120k is the stalling shape (all 5/5 stalled on the tg120k first leg, stage4-window-
record §3; corpus bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/tg120k.ctx663838.bin,
present). NOTE: diag_leg.sh:9 hardcodes W=.../diagnostic-2026-11-28 — its records land
there regardless of DIAG_W.

Engine output (stderr goes to the config log; tr -d '\0' to read): the no-progress line
at generate.cpp:17516; stall_report :17521; release_gpu_waits :17522 (#267); abort
:17524; the stall report at :2152; the diag block twice at :2166-2169 (pool :2171,
verify :2172, pipeline :2173, then memory); the pipelined-loop line at :2000 (prints
only while the loop runs, generate.cpp:22693 arm / 23032 clear); the per-verifier diag
at verify.cpp:5161-5172; the #267 release at verify.cpp:556-567. 'finished in N ms'
implies H1 (kernel only awaited our doorbell); 'did not finish within 5 s' implies H2
(it spins on its own). The CUDA_LAUNCH_BLOCKING tail at 17519-17520 never prints here
(launch_blocking() returns false under STRATA_HIP_GFX906, generate.cpp:2013-2015). After
the print the engine abort()s by design — the pair supervisor respawns; stop via the
on-disk script + the supervisor state file, never an inline pattern-kill.

## E2 — the debug envs (same boot as E1, free)

| env | exact getenv line | gate |
|---|---|---|
| STRATA_PIPELINE_DEBUG | generate.cpp:575 (inside pipe_dbg_env, :574-577) | master switch |
| STRATA_PIPELINE_LOG | generate.cpp:22465 (pipe_dbg_env("STRATA_PIPELINE_LOG")) | DEBUG only — inert without DEBUG |

PIPELINE_LOG prints (stderr goes to the config log): generate.cpp:22843 the chain line;
:22969-22975 the verdict line + accepted token ids. The last verdict before the freeze
answers ON-path vs rollback vs gated-B. All 12 pipe_dbg_env sites (what DEBUG arms):
SNAP_OVERLAP :13482, THETA :20796, FORCE_MISS :20800, SWITCH :20803, LOG :22465,
TRACE :22522, DOOM_SKIP :22538, LOOKUP_PON :22658, PRESTAGE :22705, AGREE :22709,
SPEC_DEPTH :22865. PIPELINE_TRACE is useless here (memory-only until pl_drain at :23031,
written :23042-23046); STRATA_DECODE_JOBS_TRACE is ungated at :22382.

    jq '.env += {"STRATA_PIPELINE_DEBUG":"1","STRATA_PIPELINE_LOG":"1","STRATA_SPEC_WATCH":"60"}' \
       $W/configs/stage4-a2-e1.json > $W/configs/stage4-a2-e12.json
    DIAG_W=$W bash bench/fault-va/out/diagnostic-2026-11-28/diag_boot.sh E12-A2 \
      $W/configs/stage4-a2-e12.json /mnt/srcds/Strata-wt-helper-ipc/run/stage4-pin \
      3a29ea6eb0f8f00fde5444b7bb0a79055c7848406e96cc4b6709d219610f9529
    DIAG_CONFIG=$W/configs/stage4-a2-e12.json bash bench/fault-va/out/diagnostic-2026-11-28/diag_leg.sh E12-A2 tg120k

(the three keys are absent from the a2 config, so they could equally be K=V boot tokens)

## Also verified

STRATA_SPEC_WATCH ungated stall reporter (generate.cpp:25597-25620, getenv :25599,
prints no-progress + stall_report + release_gpu_waits + abort) — exact; arms do not set
it. The #267 line verify.cpp:556-567 — exact. STRATA_STAGE_TRIM gate — trim_asked at
:5780, getenv :5781.

## Unconfirmed / caveats

- gdb -p runnability as uid 1000 — FAILS, reproduced; the operator's sudo is
  password-gated. E0a is operator-gated.
- Engine thread count / dump size — unconfirmed (nothing booted, per lane rules).
- Whether tg120k re-stalls on a fresh boot — a GPU question, not tested.
- Defect-report line drift (minor): DECODE_JOBS_TRACE :22382 not :22384; pl_diag_print
  :1992-2007 not :1992-2010; release_live_verifiers :556-567 not :556-568.
- E0 and E1/E2 need SEPARATE boots: the 45 s watchdog abort()s the engine, removing
  the live target E0a needs. Order: E0 boot (a2 config as-is, 900 s watchdog), gdb
  during the freeze, stop; then the E1/E2 boot.
- Two throwaway setsid sleep 60 processes were run for the ptrace/wchan tests and
  killed; no files created or modified anywhere.
