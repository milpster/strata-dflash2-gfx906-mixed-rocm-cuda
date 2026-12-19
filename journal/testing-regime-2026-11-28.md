# The testing regime from 2026-11-28 — operator decision (recorded, not proposed)

**Status: operator-set policy.** Recorded 2026-11-28 02:05 (box clock, `date -Is`). This file changes
nothing; it writes down a decision the operator made and defines the regime from files already on disk.

## 1. The decision

> "from now on we do the fast era 140k infill plus 512-1024tok tg regime."

Operator, 2026-11-28 ~02:00. **Agents never modify a user-set regime without explicit sign-off**, and a
regime set historically is used again (`/home/srcds/.config/opencode2/additional-rules.md`: "the user
defines the testing regime, it does not get changed by any agents unless the user explicitly signs off on
it; if a benchmarking/testing regime has already been set by the user historically, it is to be used further").

## 2. The regime, defined from the records

| element | value | source (verified on disk 2026-11-28) |
|---|---|---|
| corpus | `bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin` | **796,618 B** (`stat -c %s`) |
| corpus sha256 | `65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0` | `sha256sum`, re-run today; identical to `prompt_sha256` in every `dec144k` record |
| infill | **143,893 tokens** measured | judge line `prompt 143893 tokens = 0 reused + 143893 read …` (e.g. `records/W5-B-dec-r0/B-dec144k.json` elog slice) |
| generation cap | **1024** | `port_ab_contract.py:145-147` (`max_tokens 1024` for W2/W4/W5/W6/W7), fast-era doc §1a |
| shape | `--kind tg`: request 1 cold prefill + decode, request 2 the cached continuation | `port_ab_contract.py:132-136`, runbook §3 |
| actual generated | request 1: **512/513** (W4-B-r2 516); request 2: 506–545, one 601 (W6-B-kernels-r2), 262–327 on the W6/W7 variants | elog slices, all 24 `dec144k` records |

**The answer-room arithmetic (why 512 is the band; runbook §3).** The server closes a capped reply's
thinking early, leaving the answer its reserve: `budget = max_tokens − min(max(ANSWER_RESERVE_MIN 512,
max_tokens//4), max_tokens//2)` (`run/port0218-server/serve/server.py:5507`, `ANSWER_RESERVE_MIN = 512`
at `serve/server_parts/base.py:101`). At cap 1024: `1024 − min(max(512,256),512) = 1024 − 512 = 512`.
Cap 1024 is the **fast-era dec precedent** (`port_ab_contract.py:132-147`) and it produces the 512 band.

**The arithmetic the operator may want later (recorded, not adopted).** The same rule gives
`cap − min(max(512, cap//4), cap//2)`: cap 1,536 → 1,024; cap **2,048 → 1,536**; cap **2,731 → 2,049**.
So reaching the upper 1,024–2,048 band needs a cap of **~2,048–2,731**, not 1,024 (fast-era doc §5c).
**The harness today does not offer it:** `dec144k` is pinned at 1024 and the boot plan refuses a config
that does not match its pin; a >1,024 burst would be a new shape plus a new window id.

## 3. The fast-era rows this regime reproduces

(`bench/fault-va/out/fast-era-testing-regime-2026-11-28.md` §5a table, sha `9677f761…`; figures re-read
today from the records' own elog slices, same rows.)

| leg | infill | cap | actual gen | gen tok/s | record |
|---|---:|---:|---|---|---|
| W2-B-dec r0/r1/r2 | 143,893 | 1024 | 512 | **33.7 / 32.0 / 33.3** | `records/W2-B-dec-r{0,1,2}/B-dec144k.json` |
| W5-B-dec r0–r4 | 143,893 | 1024 | 512 | **30.9 / 30.4 / 30.4 / 30.7 / 30.3** | `records/W5-B-dec-r0..r4/` |
| W4-B-dec r1/r2 | 143,893 | 1024 | 512 / 516 | **29.8 / 31.9** | `records/W4-B-dec-r{1,2}/B-dec144k.json` |

Band this regime expects: **29.8–33.7 tok/s at 512 generated after 143,893 infill**, B arm
(`15d330ea`). W6/W7 (kernel and residency axes) sit below it (22.9–28.2 / 19.4–19.6) and are not TG rows.

## 4. Gates that apply to every leg under this regime

| gate | rule | where |
|---|---|---|
| boot identity | engine + helper sha re-hashed at boot, refused unless equal to the pin; engine path and flag lines from the boot's own log | fast-era doc §1a; runbook §2c |
| tuple check | `--check` re-reads `engine started:` argv and asserts the frozen tuple | fast-era doc §1a |
| coldness | request 1 must read `= 0 reused`; `reused > 0` rejects the leg, never averages it | `port_ab_legs.py:1245-1249`; runbook §3 |
| ledger pooling | only records with the **same corpus sha** are one class (here `65594503…`); verdicts carry a 3 % band | `records.py:113-115`, `:131` |
| memory beside speed | every leg reports `max_rss_mib`, `min_avail_mib`, `max_swap_used_mib`, `max_vram_mib` | `ab9_driver.py` MemSampler; runbook §2e |
| faults | recorded verbatim; a fault aborts the window, the leg is not retried into the average | runbook §7a; fast-era doc §1g |

## 5. What it supersedes, and what it does not

- **Supersedes:** the shape of every *future* TG/benchmark window, including any follow-up lineage A/B
  run after this date — those measure 143,893-token infill + cap 1024 (→ 512–545 generated).
- **Does not supersede:** the lineage window already running (58k cold read + 512 decode + 4k leg,
  `bench/fault-va/out/lineage-ab-runbook-2026-11-28.md` §3-§4, sha `fa1dbbdc…`), authorised before this
  decision — it **completes unchanged** and its records stay their own class.
- **Operator's call, not an agent's:** any burst shape beyond cap 1,024 (~2,048–2,731 arithmetic above),
  and any new window id or contract block that would carry it.

## 6. How to run a dec144k leg (from the runbook §5 2d pattern)

```
EPID=$(jq -r .engine_pid run/prod-swift15-f16kv-mixed-supervisor.json)
HLOG=$(ls -t logs/prod-swift15-f16kv-dflash-w4-q4_0-mixed-*-helper.log | head -1)
.venv/bin/python bench/ab-v0210/rpcprof/ab9_driver.py \
  --arm <A|B|P> --leg dec144k --kind tg --ctx 796618 --max-tokens 1024 \
  --prompt-file bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin \
  --prompt-sha256 65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0 \
  --timeout 1800 --engine-pid "$EPID" \
  --out bench/fault-va/out/<window>/records/<KEY> \
  --elog <that arm's engine log> --hlog "$HLOG" \
  2>&1 | tee bench/fault-va/out/<window>/logs/<KEY>-dec144k.json
```

`--elog`: `logs/engine-prod-port0218.log` for A, `logs/engine-prod-staged-fix.log` for B/P. Record names
are `<arm>-<leg>.json` (`ab9_driver.py:392`; the runbook cites `:437`, since drifted), so **one `--out records/<KEY>/` per boot** or reps
overwrite each other; pool with `records.py` over the parent directory. Prefill alone is ~460–570 s
(W2-B 461 s … W5-B 568 s), so a leg is ~10 min plus the continuation.

**Cited docs, sha256 (2026-11-28):** `bench/fault-va/out/fast-era-testing-regime-2026-11-28.md` = `9677f7617e12ecb8b0345b34aae91c0683cf18c0f9c33d4c00e43dcb6761c076`;
`bench/fault-va/out/lineage-ab-runbook-2026-11-28.md` = `fa1dbbdcce6de44bf3a8ccd047c973280822fd6d9384e82f46223ad95a32f647`. Read-only: `sha256sum`, `stat`, `sed`, `grep`, JSON/elog reads. No boot, no GPU, no `:8009`, no engine edits.
