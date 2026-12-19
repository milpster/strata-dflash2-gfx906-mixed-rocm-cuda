# M3 protocol - the disk-restore K measurement (armed 2026-12-07)

The anchor lane's last open question. Everything below is in place and verified; what is NOT
done yet is the boot, and the boot is a serving-line decision.

## Why this window exists
The production anchor non-consumption is proven CLIENT-SIDE for the in-session chain (the 3/3
faithful soak, 2026-12-07). But the soak exercised ZERO disk restores (champion log lines
58070-58120; the whole log's last restore is at 57064) - the DISK restore path, the only path
the production defect could still be engine-side on, is UNMEASURED. K - the first index where
the parked vector diverges from the incoming prompt - names the divergence point, and decides
C2's fate (the turn-boundary publish/pin candidate: worth building only if K lands at the
reply boundary; worthless if K lands deep in the prompt body).

## What is already in place (verified this session)
- The vehicle: STRATA_DISK_BEST_TRACE=1 - the M1 trace (helper-ipc-diet 0e9eef7152; CPU
  suite 31/31; byte-identical when off: 0 stderr bytes on the unset and =0 control legs).
  One line per candidate generation at restore:
  [disk-best] serial=T n shared K a b ckpts deepest_ckpt full=<verdict> ckpt=<verdict> selected
  K carries BOTH token ids (a, b); the verdicts name the rejecting bound
  (p<1 / p>T / p>=n / p>shared / image / ok) - anchor-too-long separates from divergence-below.
- The boot: bench/fault-va/diag_boot.sh --set-env STRATA_DISK_BEST_TRACE=1 (the M2 allowlist
  landed at efc8065dc7; the truthy-only arm accepts exactly 1; =0 is the control boot).
  Pair-boot/stop contract: diag_boot.sh + diag_stop.sh (the proven 2026-11-28 pair).
- The gate: a disk-restore line MUST appear in the leg window - without it the leg exercised
  the live path only (best() is not called there) and is VOID; rerun with a real restart.

## The protocol (one window)
1. Preconditions (oracle round 3, 06:5x): APPROVED - no pending M1 repairs. A fresh
   helper-ipc-diet engine build at >= 0e9eef7152 - oracle P1: M1 is in NO engine binary
   (grep 'disk-best' = 0 in build-906/strata, the .a, stage1/stage3/fixadmit, the pinned prod
   engine; positive control 2 in the CPU test binary). The fresh build is DONE by the parent
   (see the journal's 06:5x-07:xx entries); record the fresh binary's sha + grep count.
   Expect the champion's ldd shape (libhipblas.so.2 + libamdhip64.so.6 -> /opt/rocm-6.1.0/lib;
   librocblas.so.4 -> /home/srcds/rocm-gfx906-xnack/lib) - anything else is a misbuild.
   ARMING (oracle P2): the launcher's env -u list does NOT strip STRATA_DISK_BEST_TRACE and
   child_env (serve/server.py:4522-4536) starts from os.environ - so arming is ONE EXPORT
   (STRATA_DISK_BEST_TRACE=1 ./launch-prod-...-anchor-armed.sh), no config edit; rollback =
   unset the export. (=0 or unset is the control.)
   COLD RE-OPEN NOTE (oracle Q2): guard 3 proves the FILE nests but not that a cold re-open
   rebuilds the same rung from the folder (conversation_disk_cache.cpp:145 directory scan) -
   matters only for a server RESTART; if the K window uses a restart, expect the re-scan
   behavior and record it.
2. stop-prod.sh (the only legal kill path; TERM the supervisor via its state file first -
   stop-all.sh does this and verifies 20 s of quiet).
3. The diagnostic pair-boot with the trace armed (a =0 control boot is recommended first:
   it proves the window is the trace's).
4. The trigger - a REAL session replacement: run a two-turn conversation on a fresh
   conversation id, let it park (idle), STOP and RE-BOOT (same cache dir), send the next
   turn. The restore line must fire; the [disk-best] lines print K.
5. Read the trace: decode the tokens at K in both vectors and classify:
   - reply boundary -> C2 is worth building: take K to the oracle with the evidence.
   - prompt-body rewrite -> C2 gains nothing: the app-side ticket stands as the fix
     (bench/fault-va/out/prod-app-history-rewrite-ticket-20261207.md - final).
   - system-prompt churn -> app-side: the ticket's remedy section.
6. Restore prod on the champion anchored launcher (setsid; health 200; engine sha via
   /proc/<pid>/exe; anchor env live; one real completion).
7. Journal: the trace lines + the restore line + the decoded K tokens + the classification
   + the fresh binary's sha; push.

## Decision hooks
- The boot binary is a non-champion engine on the serving lane: the promotion decision is
  the OPERATOR's (the agent promotes nothing). The GPU window's precedent (the armed
  candidate pin + journaled verdicts) is the shape this window takes.
- C2's fate rides on K (step 5).
- The 2*lent default decision (evidence pack journaled) can share the same down-period if
  the operator prefers one window for both.
