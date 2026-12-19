DO NOT RUN UNTIL EXPLICIT APPROVAL

Offline-prep manifest for the split-30 vs split-32 loop A/B, 2026-12-10.
No command in this file has been executed. The live window (prod stop -> measurement
-> prod restore) is delegated to a Surplus DeepSeek V4.1 1017 subagent only after:
  1. the operator sends READY TO RUN referencing these Oracle-reviewed artifacts, and
  2. the Prod-model review is finished.
Stop on the first gate mismatch; never skip a safeguard to finish. Restore the same
Swift serving instance on success, failed check, rejected start or interruption.

FIXED PINS (actual files, not labels)
  engine   /mnt/srcds/Strata-wt-looped/build-looped/strata
           sha256 5d3cfab21a8b68eb75ffbd98723eb8df80d279caa50a0c3c1d9d746ead9586ae
  helper   /mnt/srcds/Strata/run/candidate-pin-20261210-elide-devbuf/rpcw-cuda/strata-expert-helper
           sha256 bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b
  adapter  /mnt/srcds/Strata/run/loop-window-20261210/adapter/ckpt_final.safetensors
           sha256 021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602
  restore  /mnt/srcds/Strata/run/candidate-pin-20261210-elide-devbuf/rpcw-hip/strata
           sha256 54af717a24a0353758252c25ff43c5555fff05c26062f84daae73875f8cd8126
  restore config /mnt/srcds/Strata/prod-config-20261210-elide-devbuf.json
           sha256 692deb815c5dd86ffdf4bc32ed959d116539eeee9c6f868056a8783eada4f7d3
  prior pin /mnt/srcds/Strata/run/candidate-pin-20261210-looped-two-pass/rpcw-hip/strata
           sha256 800ab76209370c6fd85ece876c88c473fd387a6e64958fb8da33c178f9bbe37f
           DO NOT USE: it is not the requested final build.

STAGING
  ROOT=/mnt/srcds/Strata/run/loop-split-ab-20261210
  WT=/mnt/srcds/Strata-wt-convwindow/bench/conv-cache-window/split-ab-20261210
  WORKDIR=/mnt/srcds/Strata-wt-convwindow
  PINS=$ROOT/pins/loop-two-pass  (rpcw-hip/strata, rpcw-cuda/strata-expert-helper)
  ADAPTER=$ROOT/adapter/ckpt_final.safetensors
  Evidence: $ROOT/PINS.json, $ROOT/evidence/*.txt
  Runs: $ROOT/runs/<split>/<phase>  (distinct out and cache per run)

WHY run_arm.py EXISTS
  The reviewed runner reads one module-level CONFIG for both the window boot and
  the champion restore. run_arm.py sets the arm config only inside prepare_window();
  stop/restore keep the production CONFIG. It is a config-scope adapter, not a new
  harness. No runner source file is changed.
  Identity: four traced S boots (--legs S --solo-trace-mirror) log every emitted
  token id, terminal included, to the launcher's timestamped log. read_solo_trace.py
  binds the ids to the one finished S leg and the boot. Three comparisons
  (30-30, 32-32, 30-32) must report identical true, terminal_identical true and
  matching engine/helper/adapter pins. Each A1 leg then runs --solo-parity with
  those three JSONs; preflight refuses before STEP 1 on any mismatch.

A. READ-ONLY PRE-RUN CHECKS (still operator-gated; no boot)
  cd $WORKDIR
  sha256sum /mnt/srcds/Strata-wt-looped/build-looped/strata \
    /mnt/srcds/Strata/run/candidate-pin-20261210-elide-devbuf/rpcw-cuda/strata-expert-helper \
    /mnt/srcds/Strata/run/loop-window-20261210/adapter/ckpt_final.safetensors
  python3 -m json.tool $ROOT/arms/split-30/config.json >/dev/null
  python3 -m json.tool $ROOT/arms/split-32/config.json >/dev/null
  python3 bench/conv-cache-window/selftest_safety.py
  git diff --check
  # Then confirm the live incumbent and restore pin, and that no other workload owns
  # the cards. Do not stop an unowned workload.
  python3 -m json.tool /mnt/srcds/Strata/run/prod-swift15-f16kv-mixed-supervisor.json
  python3 -c 'import urllib.request;print(urllib.request.urlopen("http://127.0.0.1:8009/health",timeout=5).read().decode())'

B. WINDOW RUN TEMPLATE (each command is one full stop -> boot -> legs -> restore)
  cd $WORKDIR
  python3 $WT/run_arm.py $ROOT/arms/split-30/config.json \
    --execute --out $ROOT/runs/split-30/S-r1 \
    --window-bin $ROOT/pins/loop-two-pass --window-sha 5d3cfab21a8b68eb75ffbd98723eb8df80d279caa50a0c3c1d9d746ead9586ae \
    --legs S --no-step5 --no-parity-gate --solo-trace-mirror \
    2>&1 | tee $ROOT/runs/split-30/S-r1.log

  The four parity boots (terminal-id proof) keep --legs S --solo-trace-mirror:
    split-30 S-r2, split-32 S-r1, split-32 S-r2
  Each uses its own --out and therefore its own empty window-cache.
  --no-step5 avoids the unrelated champion comparison; --no-parity-gate avoids the
  non-gating pre-boot probe. The reviewed stop/restore safety gates stay in force.

  The two timed legs are separate --legs A1 commands and never use the mirror:
  python3 $WT/run_arm.py $ROOT/arms/split-30/config.json \
    --execute --out $ROOT/runs/split-30/A1 \
    --window-bin $ROOT/pins/loop-two-pass --window-sha 5d3cfab21a8b68eb75ffbd98723eb8df80d279caa50a0c3c1d9d746ead9586ae \
    --legs A1 --no-step5 --no-parity-gate \
    --solo-parity <30-30.json> <32-32.json> <30-32.json> \
    2>&1 | tee $ROOT/runs/split-30/A1.log
  (split-32 A1 is the same with its own arm config and --out.)
  Six clean runs take about 65-75 minutes: four S parity boots at ~315 s prompt each
  (det-1/records/S/engine.log.txt:129) and two A1 legs at ~613 s (window-gate-4 A1
  engine.log.txt:243,248), plus boot, restore and preparation. Oracle's estimate.
  Each A1 preflight refuses before STEP 1 unless all three comparisons are
  identical, terminal-id identical, complete, and carry this leg's engine, helper
  and adapter pins and split.
  Both window boots use the same runner logging/profiling path (the runner arms
  STRATA_DISK_BEST_TRACE=1 for both arms); no per-arm profiling flag is added.

  BETWEEN RUNS (required gate; run N finished and verified, run N+1 not started)
  Run this before every next run; it is required operating procedure, not yet
  automated. The copy definition, the 78 GiB versus 121 GiB comparison and the
  rationale are in "disk, clean six runs" in G; the exact commands are here because
  this is the moment the next run starts.
  Testable finished condition (check 1 must exit 0): the pid file is absent, or the pid
  it names is dead; never remove while the run is alive. Run N+1 has not started when
  its <out> has no live pid file and its preflight has not passed.
  Candidates only: $ROOT/runs/split-30/* and $ROOT/runs/split-32/*. Never touch
  $ROOT/../loop-window-20261210/window-gate-* (window-gate-4 excluded by name): the
  accepted A1 record is
  /mnt/srcds/Strata/run/loop-window-20261210/window-gate-4/records/A1/leg.json
  (sha256 0431e1937a70f2020cc159aebda9b5a1e90311aa085b5b28e122697ff3acf3d2).
  For the finished run, <run out>=its --out and <run_name>=its basename; every numbered
  check must exit 0 before the next step:
    # 1. finished: the pid file is absent, or its pid is dead
    [ ! -f $ROOT/runs/<run_name>.pid ] || ! kill -0 "$(cat $ROOT/runs/<run_name>.pid)" 2>/dev/null
    # 2. the park record is complete and parseable
    python3 -m json.tool <run out>/pre-window-park.json >/dev/null
    # 3. steps 3 to 5 run in <run out>; record the copy that is about to go
    cd <run out>
    find ./pre-window-park -type f -print0 | sort -z | xargs -0 sha256sum > removed-pre-window-park.sha256
    # 4. manifest of retained files and the removal record; the manifest find is pruned
    #    (-path './pre-window-park' -prune), so the removed copy is not listed in
    #    SHA256SUMS; the removed .sess are recorded in removed-pre-window-park.sha256
    find . -path './pre-window-park' -prune -o -type f ! -name SHA256SUMS -print0 \
      | sort -z | xargs -0 sha256sum > SHA256SUMS
    sha256sum <run log> >> SHA256SUMS
    # 5. verify both records, remove this run's copy, then re-measure
    sha256sum -c SHA256SUMS
    sha256sum -c removed-pre-window-park.sha256
    rm -rf ./pre-window-park
    df -B1 /mnt/srcds/Strata
  Stop if any check fails, if the path is the protected A1 directory, or if free space
  does not clear the 20 GiB working floor plus the next run's own need.

C. IDENTITY GATES BEFORE ANY TIMED REPLAY
  Stored-ID source: .sess TOKENS int32 via
    /mnt/srcds/Strata/tools/sess_token_compare.py (commit 9d036c3744, read-only).
  WHAT THE .sess HOLDS (proven 2026-12-10 from generate.cpp:18976-18984 and
  src/core/conversation_file.cpp:756,832): the stored array is the 75976 prompt
  ids plus gen0 only; count=75977=75976+1. The emitted terminal id (gen1;
  completion_tokens=2 counts gen0+gen1) is NOT stored. The comparator's
  "generated" span is the file's last N tokens (t[-N:]), so :2 read [last prompt
  id, gen0]; :1 reads gen0 only. Use :1 below.
  Bind each S leg to its own final-park capture:
    L=$ROOT/runs/<split>/S-rN/records/S/leg.json
    read_run requires http_status 200, prompt_tokens 75976, completion_tokens 2,
      payload_sha256 16ccf23bf37180cf20ee80ed7beee7af4f183de49231c99e4add884725bc922b,
      and exactly completion_tokens traced ids.
    The .sess capture is optional corroboration: when exactly one captures entry with a
    file is present, read_run checks count == 75977 and gen0 == the first traced id; a run
    with no capture still passes read_run. Do not gate on a captures entry.
    The stored-ID comparisons below are a separate explicit step and need the captures;
    stop that step if a capture is missing, stale, cache-prefix or short.
  Run exactly three stored-ID comparisons, all before A1 (:1 = gen0 only):
    S=/mnt/srcds/Strata/tools/sess_token_compare.py
    python3 $S --anchor-index 75975 \
      --pair "<S30-r1 capture>:1 <S30-r2 capture>:1"
    python3 $S --anchor-index 75975 \
      --pair "<S32-r1 capture>:1 <S32-r2 capture>:1"
    python3 $S --anchor-index 75975 \
      --pair "<S30-r2 capture>:1 <S32-r2 capture>:1"
  Required output for every pair:
    both sanity lines end "anchor_idx=75975 -> OK"
    "generated lengths: 1 vs 1"
    "generated identical: True"   # gen0 only, not the terminal id
    equal capture sha256(int32 LE)
    equal payload_sha256 16ccf23bf...
  These prove prompt + gen0 identity ONLY; they do NOT prove the terminal id.
  TERMINAL-ID PARITY (implemented 2026-12-10; runtime parity is proven only by the
  live comparisons below, the stored-ID check above only corroborates prompt+gen0):
    1. Run the four traced S parity boots (--legs S --solo-trace-mirror): a
       project-owned mirror of the served work directory differs by exactly one
       btrace line in the solo T reader. STRATA_PROD_WORK selects it only for the
       window boot and STRATA_BATCH_TRACE=1 is set only there; every other boot
       runs the original server with both stripped.
    2. Read each run after its restore:
       python3 $WT/read_solo_trace.py read --run-dir $ROOT/runs/<split>/S-rN
       The gate requires exactly one S leg, exactly completion_tokens ids, the S
       payload/prompt/completion, one launcher log line, and the selector record
       naming the mirror; it hashes the engine, helper and adapter named by the
       boot records.
    3. Write exactly three comparisons:
       python3 $WT/read_solo_trace.py compare <S30-r1 ids.json> <S30-r2 ids.json> \
         --out $ROOT/evidence/solo-30-30.json
       (32-32 and 30-32 the same way). Require identical true and
       terminal_identical true in all three.
    4. Pass those three JSONs to every A1 leg:
       --solo-parity $ROOT/evidence/solo-30-30.json \
         $ROOT/evidence/solo-32-32.json $ROOT/evidence/solo-30-32.json
       The A1 preflight rejects before STEP 1 unless each comparison is identical,
       terminal-id identical and complete, uses this leg's engine, helper and
       adapter pins, and the three name the exact pairs (30-30, 32-32, 30-32).
    Do not run A1 without the three passing comparisons.
  Archived pilot, reproduced offline: alias-1 vs alias-2 counts=75977, anchor=75975;
    :2 read [last prompt id 271, gen0] and reported generated identical True for
    those two only; :1 read [gen0] (generated lengths 1 vs 1, identical True);
    full-array sha256 b29285cb... covers prompt+gen0. See evidence/sess-token-compare.txt.
  The comparator exits 0 even on unequal spans: the explicit lines are the gate.
    Exit 0 alone is not a pass. A missing "generated identical: True", a sanity
    FAIL, a length/hash mismatch or a changed payload is a stop; do not run A1.
  Audit marker: each arm must print both stages and no line of the other arm's numbers.
    Format: src/core/verify.cpp:1669-1673 (looped build).
    Observed 2026-12-10 in arms/split-30/logs/engine.log ($ROOT/arms/split-30/logs/engine.log):
      verify: loop plan audit ok: stage [0,30) visits 2 passes {0,1} steps 44 gdn ord0 0 base 23 alloc 34 qsa ord0 0 base 7 alloc 10
      verify: loop plan audit ok: stage [30,48) visits 2 passes {0,1} steps 20 gdn ord0 23 base 13 alloc 14 qsa ord0 7 base 5 alloc 6
    Required, split 30 (both lines present):
      rg 'verify: loop plan audit ok: stage \[0,30\)' $ROOT/arms/split-30/logs/engine.log
      rg 'verify: loop plan audit ok: stage \[30,48\)' $ROOT/arms/split-30/logs/engine.log
    Required, split 32 (both lines present; prospective, split 32 has not run):
      rg 'verify: loop plan audit ok: stage \[0,32\)' $ROOT/arms/split-32/logs/engine.log
      rg 'verify: loop plan audit ok: stage \[32,48\)' $ROOT/arms/split-32/logs/engine.log
    Cross-check, all four must print nothing:
      ! rg -q 'verify: loop plan audit ok: stage \[0,32\)' $ROOT/arms/split-30/logs/engine.log
      ! rg -q 'verify: loop plan audit ok: stage \[32,48\)' $ROOT/arms/split-30/logs/engine.log
      ! rg -q 'verify: loop plan audit ok: stage \[0,30\)' $ROOT/arms/split-32/logs/engine.log
      ! rg -q 'verify: loop plan audit ok: stage \[30,48\)' $ROOT/arms/split-32/logs/engine.log
  Split identity is gated primarily by the existing layer split across 2 GPUs ... (split N)
    check and by the adapter's parity split pairs; the audit marker proves the loop-plan audit ran.
  Split marker:
    rg 'layer split across 2 GPUs: CUDA0, then CUDA1 \(split 30\)' $ROOT/arms/split-30/logs/engine.log
    rg 'layer split across 2 GPUs: CUDA0, then CUDA1 \(split 32\)' $ROOT/arms/split-32/logs/engine.log
  A1 payload must stay unchanged:
    payload_sha256 1f07079669e01da3b66e160d5bcceeadfda78073639e17a64033728109a47581
    prompt_tokens 154734
  If any gate differs, stop; do not time and do not change config.

D. TIMED REPLAY (only after C passes)
  Accepted A1 replay source: /mnt/srcds/Strata/run/loop-window-20261210/window-gate-4/records/A1/leg.json
    (sha256 0431e1937a70f2020cc159aebda9b5a1e90311aa085b5b28e122697ff3acf3d2; payload
    1f0707..., prompt 154734, completion 617). PINS.json carries this path and file hash
    in the later pin pass.
  Pin entries the merged adapter requires (key names from run_arm.py on the fix branch):
    launcher, server, run_arm, run_phase0_window, phase0_window, read_solo_trace,
    solo_trace_selector, selftest_safety, sess_token_compare (all path and sha256), plus
    runner (the loaded runner), archived_a1 (path and sha256), helper_wait_shim (path and
    sha256) and nsys.version. The pin pass writes them. The diagnostic mode also pins
    D_capture_sequence.sh (capture controller) and E_summarize_capture.py (summarizer) as
    required entries (being added on the fix branch now).
  Run the two A1 commands from B with fresh --out and cache. Save from each leg.json:
  payload_sha256, answer_sha256, prompt_tokens, completion_tokens, seconds.
  Extract the engine's own rates and expert-cache counters from the arm engine log:
    rg 'strata serve: prompt .*tok/s|expert cache' $ROOT/arms/split-30/logs/engine.log
    rg 'strata serve: prompt .*tok/s|expert cache' $ROOT/arms/split-32/logs/engine.log
  No throughput conclusion from total request time; no timing threshold; the existing
  speed gate and the 12-hour benchmark stay parked. No helper timing patch.

E. FAILURE STOP AND RESTORE
  The runner's finally block runs the restore when restore_needed and --execute.
  Success line: RESTORE OK: normal boot ready, supervisor re-enabled, trace unset.
  Failure line: RESTORE FAILED (exit N): prod is NOT back on the champion boot.
  On any failure, rejection, or interruption, keep ownership and resolve restore.
  Manual restore fallback (DO NOT RUN unless the runner's restore failed):
    # 1. fail-closed guard: every inspection must succeed and report nothing
    fail=0
    procs=$(pgrep -af 'pair_supervisor.py|launch-prod-ud-iq3xxs|serve/server.py|strata-expert-helper|strata-vision|strata-host|rpcw-hip/strata'); rc=$?
    if [ "$rc" -eq 0 ]; then
      echo "STOP: production process present:"; printf '%s\n' "$procs"; fail=1
    elif [ "$rc" -ne 1 ]; then
      echo "STOP: pgrep failed (exit $rc); inspection is not trustworthy"; fail=1
    fi
    tcp=$(ss -H -ltn 'sport = :8009'); rc=$?
    if [ "$rc" -ne 0 ]; then
      echo "STOP: ss TCP inspection failed (exit $rc)"; fail=1
    elif [ -n "$tcp" ]; then
      echo "STOP: :8009 listener present:"; printf '%s\n' "$tcp"; fail=1
    fi
    unix=$(ss -H -lx); rc=$?
    if [ "$rc" -ne 0 ]; then
      echo "STOP: ss Unix inspection failed (exit $rc)"; fail=1
    else
      # 2. each exact Unix socket pathname: a successful empty listing is safe;
      #    a match or a filter error is a stop (a surviving helper holds this name)
      for sock in run/prod-iq3xxs-ud-mixed.sock run/prod-iq3xxs-ud-mixed2.sock; do
        printf '%s\n' "$unix" | grep -F -- "$sock" >/dev/null; grc=$?
        if [ "$grc" -eq 0 ]; then
          echo "STOP: Unix socket is held: $sock"; fail=1
        elif [ "$grc" -ne 1 ]; then
          echo "STOP: Unix filter failed for $sock (grep exit $grc)"; fail=1
        fi
      done
    fi
    if [ "$fail" -ne 0 ]; then
      echo "STOP: inspection not clean; no socket is removed and prod is not started."
    else
      # 3. only now remove the two stale socket files, if present (recipe:30-34)
      cd /mnt/srcds/Strata
      rm -f run/prod-iq3xxs-ud-mixed.sock run/prod-iq3xxs-ud-mixed2.sock
      # 4. the recorded start command, exactly (recipe:42); pins are the packet restore pins
      cd /mnt/srcds/Strata && env -u STRATA_DISK_BEST_TRACE \
        STRATA_PROD_BIN=/mnt/srcds/Strata/run/candidate-pin-20261210-elide-devbuf \
        STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-20261210-elide-devbuf.json \
        setsid nohup /mnt/srcds/Strata/launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh \
        > logs/boot-normal-$(date +%Y%m%d-%H%M%S).log 2>&1 < /dev/null &
      # 5. health (recipe:25) and identity (recipe:26-29)
      python3 -c 'import urllib.request;print(urllib.request.urlopen("http://127.0.0.1:8009/health",timeout=5).read().decode())'
      python3 -m json.tool /mnt/srcds/Strata/run/prod-swift15-f16kv-mixed-supervisor.json
      # engine_pid is the top-level state field (pair_supervisor.py:400; recipe:44).
      engine_pid=$(python3 -c 'import json;print(json.load(open("/mnt/srcds/Strata/run/prod-swift15-f16kv-mixed-supervisor.json"))["engine_pid"])' 2>/dev/null)
      case "$engine_pid" in
        ''|*[!0-9]*) echo "STOP: engine_pid absent or non-numeric in the supervisor state; identity NOT verified." ;;
        *) if [ "$engine_pid" -gt 0 ] && [ -e "/proc/$engine_pid/exe" ]; then
             readlink -f "/proc/$engine_pid/exe"; sha256sum "/proc/$engine_pid/exe"   # expect 54af717a...
           else
             echo "STOP: engine_pid is zero or /proc/$engine_pid/exe is absent; identity NOT verified."
           fi ;;
      esac
      # 6. recipe last bullet (37-38): "After /health answers, cancel any session the server
      #    auto-resumed on the prod model with task_cancel, then resume it." Only if one appears.
    fi
  The restored engine must be 54af717a..., helper bd0e9971..., trace unset.

F. STOP CONDITIONS
  Wrong hard pin; deterministic mismatch that should reproduce; full-context fit
  failure; unowned GPU workload; missing audit marker; helper fault; unsafe restore.
  Stop the trial; do not authorize a fallback, config change or unrelated run.


G. HELPER-WAIT DIAGNOSTIC REPLAY (2026-12-10, staged, never timed)
  One replay of the A1 request on the v3 probe engine, the shipped helper under the
  staged nsys shim, with STRATA_HELPER_WAIT_TRACE scoped to that window boot only.
  It is not a speed measurement and never satisfies or replaces the token-ID gate.

  Replace <worktree> with the actual worktree path before running; the timestamp is generated.
  Command (the adapter sets the trace variable itself; exporting it is refused). Launch it detached:
    cd /mnt/srcds/Strata/run/loop-split-ab-20261210
    run_name=helper-wait-diag-$(date +%Y%m%d-%H%M%S)
    export run_name
    setsid sh -c 'echo $$ > runs/'"$run_name"'.pid; exec python3 <worktree>/bench/conv-cache-window/split-ab-20261210/run_arm.py \
      /mnt/srcds/Strata/run/loop-split-ab-20261210/arms/split-30/config.json \
      --execute --out <worktree>/bench/conv-cache-window/out/$run_name \
      --helper-wait-diagnostic \
      /mnt/srcds/Strata/run/loop-helper-wait-diagnostic-20261210/capture-staging \
      [--helper-wait-capture] ' \
      > runs/$run_name.log 2>&1 < /dev/null &
    sleep 1
    cat runs/$run_name.pid
    ps -o pid,sid,comm -p "$(cat runs/$run_name.pid)"
  Confirm that the pid file names the adapter (`comm` should read `python3`, the process the launch line execs) and that its session id equals its pid; if either
  is not true, do not proceed: `kill -INT` the pid and relaunch.
  The number in runs/<run_name>.pid is the pid of the shell that execs the adapter. It is the
  only working graceful stop: `kill -INT $(cat runs/<run_name>.pid)`. `$!` is the dead `setsid`
  wrapper whenever job control is on, and must never be used as the stop target. Terminal Ctrl-C does not
  reach a setsid run and is not the stop; SIGTERM and SIGKILL do not run the restore. The run's
  wall clock is not bounded by the stated 16-to-22-minute estimate, because the legs run with
  no timeout while production is down, the per-request default is 1800 s, the capture waits
  1800 s for the boot marker and 900 s for the decode marker, and the boot wait is 900 s, so
  if the log stops advancing well past the replay, run `kill -INT $(cat runs/<run_name>.pid)`.
  The log name is operator-chosen (helper-wait-diag-...), while the adapter names the evidence
  directory after its own preflight time (helper-wait-diagnostic-<YYYYmmdd-HHMMSS> under
  evidence/), so the two never match by string; the evidence directory is the authoritative one.
  --window-bin and --window-sha default to <stage>/bin and 5eea5359... . The mode
  takes no --legs, no --solo-parity and no --solo-trace-mirror, and forces one repeat;
  the adapter itself injects a single A1 leg (--legs A1). The harness then returns its
  one-leg drop-gate exit 3, and the runner reports RUNBOOK FAILED (exit 4) with "legs
  exited 3", because the adapter never passes --diagnostic-replay, the flag that accepts
  exit 3 for this mode (run_phase0_window.py:2178-2181, :1689-1690). Evidence:
  runs/adapter-diag-split30-20261210-224016.log:157 (harness exit 3) and :160 (RUNBOOK
  FAILED (exit 4)); the restore still ran (:162).
  Cited evidence: bench/conv-cache-window/out/helper-wait-diag-20261210-224016/ is cited
  by runs/adapter-diag-split30-20261210-224016.log:157-160. It is cited evidence, not
  scratch: .gitignore:139-141 ignores bench/conv-cache-window/out/, so do not remove that
  tree with git clean or any other cleanup.

  Live owner checks before the stop (all in preflight; the run refuses before STEP 1):
    - production healthy and owned; restore fallback below ready
    - staged layout: bin/rpcw-hip/strata (v3, and it must resolve under bin, or the
      runner's realpath check refuses), bin/rpcw-cuda/strata-expert-helper (the shim),
      real/rpcw-cuda/strata-expert-helper (helper bd0e9971...), nsys/, both scripts
    - nsys's first line is NVIDIA Nsight Systems version 2025.5.2.266-255236693005v0;
      the pin pass adds nsys.version = the bare build string 2025.5.2.266-255236693005v0,
      and the merged adapter refuses until it is present. No session strata-helper-hw exists
    - no leftover helper/engine/supervisor beyond the single production pair and no
      staged process; no STRATA_HELPER_WAIT_TRACE in the invoking shell
    - disk, diagnostic: the adapter computes need = 20 GiB floor + park + copy drift
      + 6.6 GiB copy + 8.0 GiB reserve (unmeasured) at preflight and refuses before the stop.
      measure-to-copy drift = the largest of the newest four .sess files, computed at preflight
      (never fixed) and recorded in the preflight output and the manifest; it covers drift
      between measuring and copying, not park rotation (the park is a step-0 snapshot).
      Measure:
        df -B1 /mnt/srcds/Strata
        stat -c '%s %Y %n' /mnt/srcds/Strata/run/prod-staged-fix-cache/*.sess | sort -k2 -n | tail -4
      Dated 2026-12-10T20:09:43Z: free 60.58 GiB, park 12.22 GiB (conv-412..415), largest
      conv-414.sess 3.74 GiB, copy 6.6 GiB (measured plus drift margin; 6.40 GiB measured
      at that reading) ->
      need 50.56 GiB, pass with 10.02 GiB headroom. The earlier 47.35 GiB example
      (2026-12-10T19:40:19Z) is exclusive of the copy-drift allowance and predates it.
    - disk, clean six runs: THE SETTLED DISK MODEL. This is the one model used by
      COMMANDS.md, README.md and LIVE_DELEGATION_BRIEF.md; cite it, do not restate it.
        peak = 20 GiB floor + sum over runs of (records_i + window_cache_i, by leg
        shape) + one park copy (the four newest production .sess at that moment) +
        one retry allowance.
      Measured terms, from disk (records and window cache are projections from
      historical runs, not copies of the park):
        S run: records 2,309,894,820 B, window cache 2,394,026,824 B
          = 2.15 + 2.23 = 4.38 GiB
          (run/loop-window-20261210/alias-1/{records,window-cache})
        A1 run: records 3,437,987,102 B, window cache 3,606,275,628 B
          = 3.20 + 3.36 = 6.56 GiB
          (run/loop-window-20261210/window-gate-4/{records,window-cache})
      Park today: the four newest .sess total 10.35 GiB. The 9.90 GiB reading this
      morning and 13.55 GiB on Dec 10 are history; the park grows upward, so 9.90 is a
      lower bound, never a safe figure.
      Planned composition 4 S + 2 A1:
        20 + 4 x 4.38 + 2 x 6.56 + 10.35 = 20 + 17.52 + 13.12 + 10.35 = 60.99 GiB today.
      Worst case, all six A1:
        20 + 6 x 6.56 + 10.35 = 20 + 39.36 + 10.35 = 69.71 GiB.
      Free space at last measurement (2026-12-11T00:26:22+01:00, `df -B1 /mnt/srcds/Strata`):
      115,548,491,776 B = 107.61 GiB.
      A retry adds roughly 4.4 to 6.6 GiB plus a second park snapshot, and nothing
      deletes a failed run's records, window cache or park copy. No rotation margin
      applies to the park: it is a step-0 snapshot, not something that rotates during a
      run. If any margin remains in an older figure, relabel it measure-to-copy drift.
      Between-runs removal, planned composition with one retry allowance:
        60.99 + 6.56 + 10.35 = 77.90, about 78 GiB. Free space 107.61 GiB fits it.
      Without the between-runs removal (worst case, all six A1, each keeping its park):
        the code computes 121.44 GiB from the unrounded bytes; the park-rounded-to-10.35
        variant is 20 + 6 x 6.56 + 6 x 10.35 = 20 + 39.36 + 62.10 = 121.46, about 121 GiB.
      Free space 107.61 GiB does not fit 121 GiB, so the removal rule in section B is
      required, not optional.
      Snapshot, not a bound: at the earlier 9.90 GiB park reading the no-removal path
      was 20 + 30.64 + 6 x 9.90 = 110.04 GiB, 2.43 GiB short of 107.61 GiB, and the
      break-even park was 9.49 GiB against today's 10.35 GiB. Recompute every term at
      preflight with the measuring commands; never copy these figures forward. The
      earlier 146 GiB figure used a 13.55 GiB park and is superseded.
      4 S + 2 A1 is the runbook's planned composition. It is procedure, not enforced:
      CAMPAIGN_RUNS = 6 (run_phase0_window.py:473) is only a budget constant, and
      nothing rejects a fifth S, a third A1, or a retry.
      Two implemented disk gates, neither of which deletes anything:
      (a) Campaign pre-step, implemented: --campaign-precheck
      (run_phase0_window.py:2338-2341; call at 2361) calls Runbook.campaign_disk_precheck
      (run_phase0_window.py:1061-1088); it computes the campaign peak at preflight and
      refuses the campaign before the first run (exit 2), stopping nothing and needing
      no --execute. It keeps its own conservative terms (floor + park + six planned
      runs' records and window caches + one retry allowance) and does not replace the
      settled planning model above. Its refusal templates, copied verbatim from
      campaign_disk_refusal (run_phase0_window.py:782-797):
        measurement error:
        "{budget['error']}; the six-run campaign peak cannot be measured, refusing rather than proceeding on a stale number"
        shortfall:
        "free space {budget['free_gib']:.1f} GiB is below the six-run campaign peak {budget['need_gib']:.2f} GiB: {budget['floor_gib']:.0f} GiB floor + park {budget['park_gib']:.2f} GiB ({budget['park_files']} newest .sess in {budget['park_dir']}) + {budget['planned_gib']:.2f} GiB planned run records and window caches + one retry allowance {budget['retry_gib']:.2f} GiB (a failed run's records, cache and park copy are never deleted). The no-removal path is {budget['no_removal_gib']:.2f} GiB; this gate deletes nothing, so free space elsewhere (or move the campaign) before the first run."
      (b) Per-run gate, implemented: incremental_disk_budget / incremental_disk_refusal
      (run_phase0_window.py:799-842) checks floor + park + copy drift + copy 6.6 GiB
      + capture reserve 8.0 GiB + the window caches actually present. 6.6 GiB is measured
      plus a copy-time margin; 8.0 GiB is an explicitly unmeasured reserve
      (run_phase0_window.py:487-488). Its refusal templates, copied verbatim from
      incremental_disk_refusal (run_phase0_window.py:824-842):
        measurement error:
        "{budget['error']}; this run's disk budget cannot be measured, refusing rather than proceeding on a stale number"
        shortfall:
        "this run is short {shortfall:.2f} GiB: free {budget['free_gib']:.1f} GiB below the run's need {budget['need_gib']:.2f} GiB ({budget['floor_gib']:.0f} floor + park {budget['park_gib']:.2f} ({budget['park_files']} newest .sess in {budget['park_dir']}) + copy drift {budget['copy_drift_gib']:.2f} + copy {budget['copy_gib']:.1f} + capture reserve {budget['capture_gib']:.1f} + {budget['window_caches_gib']:.2f} window caches actually present ({budget['window_cache_dirs']} dirs)). This gate deletes nothing, so a finished run's window cache/park copy is still counted; free space elsewhere (or move this run) before it starts."
      The code calls the largest-counted-.sess term "copy drift" (budget key copy_drift_gib);
      it measures the largest counted .sess, so it is measure-to-copy drift, not park
      rotation, and the campaign peak does not charge it.
      Neither gate deletes anything: each refuses to start when the floor plus that run's
      own need is not met. The only built pruning is --max-captures (default 4,
      phase0_window.py:2380). The campaign peak already assumes the finished-run removal
      rule has run, so its refusal points at free space elsewhere, not at deleting
      finished copies.
    - between-runs safety-copy removal (operator-approved, finished runs only). Run it at
      the section B gate between run N and run N+1. It is what keeps the campaign at
      about 78 GiB instead of about 121 GiB (comparison in "disk, clean six runs"
      above). The order is fixed:
      1. the run has finished: the pid file is absent, or its pid is dead:
           [ ! -f $ROOT/runs/<run_name>.pid ] || ! kill -0 "$(cat $ROOT/runs/<run_name>.pid)" 2>/dev/null
      2. its park record is complete: python3 -m json.tool <run out>/pre-window-park.json >/dev/null
      3. steps 3 to 5 run in <run out>. Record the copy that is about to go:
           cd <run out>
           find ./pre-window-park -type f -print0 | sort -z | xargs -0 sha256sum > removed-pre-window-park.sha256
      4. cover the retained files and that removal record with a manifest made before
         removal; the manifest find is pruned (-path './pre-window-park' -prune), so the
         copy that is about to go is not listed and a later sha256sum -c does not miss it:
           find . -path './pre-window-park' -prune -o -type f ! -name SHA256SUMS -print0 \
             | sort -z | xargs -0 sha256sum > SHA256SUMS
           sha256sum <run log> >> SHA256SUMS
      5. verify both records, then remove the copy and re-measure:
           sha256sum -c SHA256SUMS
           sha256sum -c removed-pre-window-park.sha256
           rm -rf ./pre-window-park
      The manifest covers the retained files and the removal record itself; the removed
      .sess copies are recorded in removed-pre-window-park.sha256, so a later
      sha256sum -c SHA256SUMS does not report them missing.
      The copy is run_phase0_window.py:1088-1132 Runbook.snapshot_cache: the four newest
      production .sess files copied with cp --reflink=auto to <run out>/pre-window-park, plus
      <run out>/pre-window-park.json.
      Candidates are only $ROOT/runs/split-30/* and $ROOT/runs/split-32/*. Never touch
      $ROOT/../loop-window-20261210/window-gate-*: the accepted A1 record lives at
      /mnt/srcds/Strata/run/loop-window-20261210/window-gate-4/records/A1/leg.json
      (sha256 0431e1937a70f2020cc159aebda9b5a1e90311aa085b5b28e122697ff3acf3d2) and is
      protected by name. Never remove any run's records, manifests, logs or reports,
      evidence/, the accepted A1 leg record, any pinned file, any config, or the currently
      running run's copy, under any free-space pressure. After each removal, re-measure
      free space and start the next run only if it clears the 20 GiB working floor plus
      that run's own need.
    - capture choice recorded; the controller starts before the request is sent

  Reports land in run/loop-split-ab-20261210/evidence/helper-wait-diagnostic-<ts>/
  (diagnostic.json marks the never-timed mode; manifest.json names the pins and the request
  hash; capture/ holds nsys-rep and sqlite; summary.txt is E's output; capture-controller.log
  is D's). Never under a production path.

  Expected length: 16 to 22 minutes. The A1 replay alone is 586,971 ms prompt +
  26,481 ms decode = 10.2 min (window-gate-4/records/A1/engine.log.txt:243,248), plus
  boot ~1.5 min, capture export/summary a few minutes, restore ~1.5 min and preparation.

  Manual restore fallback for the shim case (only if the runner's restore failed):
    /usr/local/cuda/bin/nsys shutdown --session=strata-helper-hw --kill=none
    # if the real helper child survives, TERM then KILL it by the recorded pid
    # then the same four restore steps as section E:
    # 1. fail-closed guard: every inspection must succeed and report nothing
    fail=0
    procs=$(pgrep -af 'pair_supervisor.py|launch-prod-ud-iq3xxs|serve/server.py|strata-expert-helper|strata-vision|strata-host|rpcw-hip/strata'); rc=$?
    if [ "$rc" -eq 0 ]; then
      echo "STOP: production process present:"; printf '%s\n' "$procs"; fail=1
    elif [ "$rc" -ne 1 ]; then
      echo "STOP: pgrep failed (exit $rc); inspection is not trustworthy"; fail=1
    fi
    tcp=$(ss -H -ltn 'sport = :8009'); rc=$?
    if [ "$rc" -ne 0 ]; then
      echo "STOP: ss TCP inspection failed (exit $rc)"; fail=1
    elif [ -n "$tcp" ]; then
      echo "STOP: :8009 listener present:"; printf '%s\n' "$tcp"; fail=1
    fi
    unix=$(ss -H -lx); rc=$?
    if [ "$rc" -ne 0 ]; then
      echo "STOP: ss Unix inspection failed (exit $rc)"; fail=1
    else
      # 2. each exact Unix socket pathname: a successful empty listing is safe;
      #    a match or a filter error is a stop (a surviving helper holds this name)
      for sock in run/prod-iq3xxs-ud-mixed.sock run/prod-iq3xxs-ud-mixed2.sock; do
        printf '%s\n' "$unix" | grep -F -- "$sock" >/dev/null; grc=$?
        if [ "$grc" -eq 0 ]; then
          echo "STOP: Unix socket is held: $sock"; fail=1
        elif [ "$grc" -ne 1 ]; then
          echo "STOP: Unix filter failed for $sock (grep exit $grc)"; fail=1
        fi
      done
    fi
    if [ "$fail" -ne 0 ]; then
      echo "STOP: inspection not clean; no socket is removed and prod is not started."
    else
      # 3. only now remove the two stale socket files, if present (recipe:30-34)
      cd /mnt/srcds/Strata
      rm -f run/prod-iq3xxs-ud-mixed.sock run/prod-iq3xxs-ud-mixed2.sock
      # 4. the recorded start command, exactly (recipe:42); pins are the packet restore pins
      cd /mnt/srcds/Strata && env -u STRATA_DISK_BEST_TRACE \
        STRATA_PROD_BIN=/mnt/srcds/Strata/run/candidate-pin-20261210-elide-devbuf \
        STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-20261210-elide-devbuf.json \
        setsid nohup /mnt/srcds/Strata/launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh \
        > logs/boot-normal-$(date +%Y%m%d-%H%M%S).log 2>&1 < /dev/null &
      # 5. health (recipe:25) and identity (recipe:26-29)
      python3 -c 'import urllib.request;print(urllib.request.urlopen("http://127.0.0.1:8009/health",timeout=5).read().decode())'
      python3 -m json.tool /mnt/srcds/Strata/run/prod-swift15-f16kv-mixed-supervisor.json
      # engine_pid is the top-level state field (pair_supervisor.py:400; recipe:44).
      engine_pid=$(python3 -c 'import json;print(json.load(open("/mnt/srcds/Strata/run/prod-swift15-f16kv-mixed-supervisor.json"))["engine_pid"])' 2>/dev/null)
      case "$engine_pid" in
        ''|*[!0-9]*) echo "STOP: engine_pid absent or non-numeric in the supervisor state; identity NOT verified." ;;
        *) if [ "$engine_pid" -gt 0 ] && [ -e "/proc/$engine_pid/exe" ]; then
             readlink -f "/proc/$engine_pid/exe"; sha256sum "/proc/$engine_pid/exe"   # expect 54af717a...
           else
             echo "STOP: engine_pid is zero or /proc/$engine_pid/exe is absent; identity NOT verified."
           fi ;;
      esac
      # 6. recipe last bullet (37-38): "After /health answers, cancel any session the server
      #    auto-resumed on the prod model with task_cancel, then resume it." Only if one appears.
    fi
  Then verify: health 200, state pids, engine 54af717a..., helper bd0e9971...,
  config 692deb81..., and the engine environ free of STRATA_HELPER_WAIT_TRACE and
  STRATA_PROD_WORK, STRATA_BATCH_TRACE, PYTHONDONTWRITEBYTECODE, PYTHONPYCACHEPREFIX.
