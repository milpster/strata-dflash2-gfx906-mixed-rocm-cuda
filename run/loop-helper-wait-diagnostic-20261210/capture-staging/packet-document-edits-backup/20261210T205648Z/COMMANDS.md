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
  Audit marker (must be present in the arm engine log):
    rg 'verify: loop plan audit ok' $ROOT/arms/split-30/logs/engine.log
    rg 'verify: loop plan audit ok' $ROOT/arms/split-32/logs/engine.log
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
  Command (the adapter sets the trace variable itself; exporting it is refused):
    python3 /mnt/srcds/Strata-wt-convwindow/bench/conv-cache-window/split-ab-20261210/run_arm.py \
      /mnt/srcds/Strata/run/loop-split-ab-20261210/arms/split-30/config.json \
      --execute --out <worktree>/bench/conv-cache-window/out/helper-wait-diag-$(date +%Y%m%d-%H%M%S) \
      --helper-wait-diagnostic \
      /mnt/srcds/Strata/run/loop-helper-wait-diagnostic-20261210/capture-staging \
      [--helper-wait-capture]
  --window-bin and --window-sha default to <stage>/bin and 5eea5359... . The mode
  takes no --legs, no --solo-parity and no --solo-trace-mirror, and forces one repeat.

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
    - disk, diagnostic: the adapter computes need = 20 GiB floor + park + cache rotation
      + 6.6 GiB copy + 8.0 GiB reserve (unmeasured) at preflight and refuses before the stop.
      cache rotation = the largest of the newest four .sess files, computed at preflight (never
      fixed) and recorded in the preflight output and the manifest; an allowance for growth
      while production writes, not a guarantee of how much the live cache can grow. Measure:
        df -B1 /mnt/srcds/Strata
        stat -c '%s %Y %n' /mnt/srcds/Strata/run/prod-staged-fix-cache/*.sess | sort -k2 -n | tail -4
      Dated 2026-12-10T20:09:43Z: free 60.58 GiB, park 12.22 GiB (conv-412..415), largest
      conv-414.sess 3.74 GiB, copy 6.6 GiB constant (6.40 GiB measured at that reading) ->
      need 50.56 GiB, pass with 10.02 GiB headroom. The earlier 47.35 GiB example
      (2026-12-10T19:40:19Z) is exclusive of the cache-rotation allowance and predates it.
    - disk, clean six runs: need = 20 GiB floor + runs x (park + captures + window cache).
      park = the newest four .sess by mtime in /mnt/srcds/Strata/run/prod-staged-fix-cache,
      the same selection the code makes; it grows while production writes. Measured
      2026-12-10: 14,223,042,444 B = 13.25 GiB and 14,552,853,652 B = 13.55 GiB.
      At a 13.55 GiB park, captures ~4.4 GiB (S capture 2.15 GiB at 75,977 tokens) and
      window cache ~3 GiB: 20 + 6 x (13.55 + 4.4 + 3) = about 146 GiB. Recompute at
      preflight with the measuring commands above. The measured 132.92 GiB after the approved
      cleanup (2026-12-10T21:19:47 local) does not cover it: either remove the safety copies
      of finished runs between runs (operator approval required) or free more space first.
      Today the runner's gate is a flat 20 GiB (run_phase0_window.py:1693), so it does not
      cover these terms. The only pruning is --max-captures (default 4,
      phase0_window.py:2165); no between-runs prune step is built.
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
