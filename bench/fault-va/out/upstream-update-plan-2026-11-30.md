# Upstream update plan 2026-11-30 — phase 2: the integration plan (NO EXECUTION until the operator says go)

Branch fixer/residual-separating-20261128. Plan document only: no code changes, no merges, no builds, no boots.
Inputs: upstream-analysis-2026-11-30.md (phase 1, 43fe672651), upstream-check-2026-11-29.md,
seam-gpu-fault-diagnosis-2026-11-30.md. Tags: [M] measured/read from an artifact, [D] derived from code,
[S] static analysis not run, [U] unresolved.

## Refs (verified phase 1)

| item | value |
|---|---|
| upstream tip | 8db8753d 2026-11-28 (release prep 0.1.71) |
| merge-base | 54828c7e 2026-11-06 |
| upstream we lack | 3,227 (2,667 non-merge); ours 7,211 on this branch |
| seam carrier | fixer/answer-room-seam-20261129 @ 0c6b2dde97 (seam worktree /mnt/srcds/Strata-wt-...); seam symbols NOT on this residual branch |
| prod pin | run/champion-pin-20261130-seam, engine sha 36c450bc24..., config prod-config-champion-20261130-seam.json |
| layout | upstream 0.2.16 move: app/ engine/ terminal/ docs/; ours still src/ include/ serve/ |
| tags | upstream v0.2.23, ours 0.2.11 (12 behind) |

## 1. Scope decision per MATTERS theme
(PENDING)

## 2. Integration strategy
(PENDING)

## 3. Collision resolutions, pre-decided
(PENDING)

## 4. Validation regime
(PENDING)

## 5. Rollout
(PENDING)

## 6. Risks
(PENDING)
