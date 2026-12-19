# Upstream check 2026-11-29 — critical overlap, re-merge conflict-heavy

Operator's instruction ("use an agent running on swift 1.5 / prod to check upstream for changes we
dont have"); the agent ran on the local prod engine (llamacpp/swift-1.5-iq3_xxs, pid 811706's
server) 23:1x-23:3x, read-only git research.

## The finding

Upstream (github.com/Niko1221/Strata, remote already configured as origin) churned THE SAME hot
files we changed tonight, since merge-base 548c7e (2026-11-06; upstream tip 8db8753d, 2026-11-28):

| file | upstream commits | our commits |
|---|---|---|
| src/program/generate.cpp | 220 | 872 |
| serve/server.py | 123 | 450 |
| serve/test_server.py | 27 | 176 |
| strata_control/tune_engine.py | 3 | 6 |
| pin_budget.hpp / expert_helper_reserve.hpp / pool_expert_store.cpp / pool_expert_cache.cpp | 0 | — |

Counts: upstream main has 3,227 commits we lack; we have 7,337 upstream lacks. Newest upstream tag
v0.2.23 (we carry 0.2.11 — 12 tags behind). Tag fetch partially rejected on v0.2.7-v0.2.9
(pre-existing local tags, left untouched).

Top upstream commits we lack: 8db8753d release prep 0.1.71 inkling · 90577e65 inkling2 cuda
atomic-free MoE prefill · 5c1c5905 terminal settings register regen · 93e5e393 RCO TC prefill
8-token-groups IQ4_NL · ca536f2b cuda auto kv-offload when experts won't fit · 6cbe48e0 5090 C1
fixed-cost draft policy · e473dc98 serve >=128 prompt tok/slot/step burst · 5e8fc53d docs SETTINGS
regen · 8170ffb0 register DRAFTPOL switches · d6d0e90f 5090 C1 tokens-per-ms draft policy + PDL.

## Verdict

Re-merge upstream = CONFLICT-HEAVY, not trivial: dual-writes on generate.cpp / server.py /
test_server.py at hundreds of commits per side; the full diff spans 14,101 files (+/-1.5M lines).
The merge-base is recent (2026-11-06), so a staged per-file reconciliation is feasible but must be
manual, file by file, starting with those three.

## Consequence for tonight

None: the promoted pin is our binary; upstream integration is a separate future task. The next
upstream merge must reconcile those three files against tonight's cold-fill + seam work — plan it
as a dedicated lane, not a routine merge.
