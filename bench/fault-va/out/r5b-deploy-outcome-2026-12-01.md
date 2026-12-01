# R5b deployment outcome — 2026-12-01

The operator signed the full deploy (18:3x) and the trio-first correction (23:0x). Executed 23:09-23:16.

## The sequence (all steps parent-run)

| # | Step | Result |
|---|---|---|
| 6a | bash run/r5b-deploy-folded-union.sh | OK: backup run/port0218-server/serve/backup-20261201-220912/ (the pre-deploy pair), the two-file copy, sha post-verify EXACT (server.py cbc17be71d57..., expert_heat.py a88146be95...) |
| 7a-1 | bash stop-prod.sh | OK: 0 strata prod processes remain |
| 7b-1 | the launcher (WITHOUT STRATA_PROD_CONFIG) | WRONG-TUPLE BOOT (see below): stopped immediately |
| 7a-2 | bash stop-prod.sh (the correction) | OK: 0 processes remain |
| 7b-2 | STRATA_PROD_CONFIG=prod-config-champion-20261201-ports.json + the launcher | OK: serving the champion tuple |
| 7c | the smoke | PASS (the table below) |
| 7d | this record + the evidence commit | this commit |

## The wrong-tuple incident (caught by the smoke's identity check, zero impact)

The first boot (23:09, log prod-...-230931-1338974.log) used the launcher's DEFAULT config
(prod-config-port0218-userptr0.json, the stale 2026-11-25 promoted tuple): engine
run/port0218-nohuge-bin/rpcw-hip/strata sha16 15d330ea, budget 2000. The smoke's boot-identity
check (the standing rule: verify the tuple from the boot lines) caught it before any traffic;
stopped at 23:12, re-booted 23:13 with STRATA_PROD_CONFIG set. LESSON (open item): the launcher's
default config is stale; every prod boot must carry the env, or the launcher default should be
updated to the champion config (an operator-gated change; noted here, not done).

## The smoke (step 7c, against the 23:13 boot)

| Check | Result |
|---|---|
| health | 200, model swift-1.5-ud-iq3xxs-managed, context 262144 [M] |
| boot identity | engine /mnt/srcds/Strata/run/candidate-pin-20261201-upstream-ports/rpcw-hip/strata, /proc sha16 6e2b48f45d26fa20 EXACT (the champion), budget 60000, level high [M] |
| a real completion | "smoke ok" returned, finish stop, 58 prompt / 36 completion tokens [M] |
| GET /api/expert-heat | the route LIVE: the designed 404 body "this model does not save its expert profile (expert_profile_save in its config)" — the #5723 endpoint + companion deployed and functioning; the champion config does not set expert_profile_save, so the 404 is the documented behavior [M] |
| keep-capability | the streaming round-trip completed (chunked, finish stop); the can_keep seams carry the base markers (4/3/3/3) and G1's hold/keep suite passed 456/456 twice [M] |
| kernel faults | 0 since the boot [M] |

## The deployed state

- run/port0218-server/serve/server.py = the folded union (11/11 features incl. the #5787 trio carry),
  sha256 cbc17be71d57693b35ee7be2c7129dbeb748886c3e884375abe9e38ce6446332
- run/port0218-server/serve/expert_heat.py = the #5723 companion, sha256 a88146be9533806ec17848c179d1df53e3021c99e8e1917af8704814b306399c
- Rollback: cp run/port0218-server/serve/backup-20261201-220912/{server.py,expert_heat.py} back + the restart pair (with STRATA_PROD_CONFIG).
- The sampler re-attaches on boot (pid 333724); the supervisor pair runs gen 1 since 23:13.
