# R5b deployment plan — the folded-union server deploy, 2026-12-01

The operator signed the full deploy ("Run the full deploy", 18:3x). The fold lane (swift, ses_dcd52b1a)
builds + G1-validates the deliverable; the parent runs the deploy below. This record pre-stages every step.

## The deliverable (from the fold lane, parent-verified before any step runs)

- bench/fault-va/out/upstream-ports-window-20261201/union-server.py — the folded file (the campaign UNION + the classified drift: #6055, #4622, #6081, #5723, #4636, #5787, can_hold, + the variant folds)
- bench/fault-va/out/upstream-ports-window-20261201/expert_heat.py — the #5723 companion (the deploy needs BOTH files)
- bench/fault-va/out/upstream-ports-window-20261201/r5b-union-fold.md — the fold record (per-feature table, [M]/[D] tags, the marker check)
- G1 re-run: 456/456, 0 failures (the scratch-worktree run, the exact command from upstream-ports-g0-g2-2026-12-01.md)
- The marker check: PEER_STALL_S=4, ANSWER_RESERVE_MIN=3, FIT_MIN_ROOM=3, can_keep=3 in the folded file

## Steps 5-7 (parent-run, in order)

| # | Step | Command / evidence |
|---|---|---|
| 5a | Parent verification | Read the fold record; grep the markers; py_compile; confirm the G1 result in the record + the commit trail |
| 5b | The sha-pin | sha256 of the final union-server.py + expert_heat.py recorded in the fold record (already inside r5b-union-fold.md) |
| 6a | The deploy | bash run/r5b-deploy-folded-union.sh (pre-staged, committed e752022eb2): the timestamped backup of the live pair + the two-file copy + the sha post-verify; exit 0 required |
| 7a | Stop prod | bash stop-prod.sh (SEPARATE invocation; the engine is :8009-only, no subagent mid-turn) |
| 7b | Boot prod | bash launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh (SEPARATE invocation; the launcher runs $WORK/serve/server.py from run/port0218-server, so the new file is picked up) |
| 7c | The smoke | (1) health 200; (2) the boot identity lines (engine sha 6e2b48f4, pin candidate-pin-20261201-upstream-ports, budget 60000); (3) one real completion probe; (4) the expert-heat endpoint check (GET /api/expert-heat — the #5723 fold's proof the route imports); (5) one keep-capability round-trip (a tool-carrying prompt — the can_keep seam alive end to end) |
| 7d | The records | Commit the deploy evidence + this plan's outcome on the bench branch (pathspec-limited); the batch push rides the window's close |

## Rollback (one step, tested path)

- cp run/port0218-server/serve/backup-<stamp>/{server.py,expert_heat.py} back + the restart pair — the backup dir is written by the deploy script itself before the copy.

## Guards

- The engine always serves :8009; stop and boot are separate invocations; kills via on-disk scripts only; elogs read with tr -d '\0'.
- Prod goes down ONLY at step 7a, only when no subagent is mid-turn on the local lane, and only for the minimal window (~2-3 min).
- The sampler (pid 333724) is not touched; it attaches to the new engine generation on boot.
