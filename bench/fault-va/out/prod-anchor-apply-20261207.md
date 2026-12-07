# Prod prompt-re-read fix (STRATA_GEN_ANCHOR=1) — ARMED, not applied

Armed 2026-12-07 by the fixer. Operator-authorized: "once verified, dispatch fixer to immediately
get prod fixed". Nothing was booted, no GPU touched, :8009 untouched, no live file modified.
The parent applies this at the first legal prod-down window.

## 1. What the fix does

Prod re-reads prompts it already holds. From `logs/engine-prod-champion-20261129.log` (2,565
`prompt N tokens = X reused + Y read` lines): 25.66 M prompt tokens read, of which 17.86 M
(69.6%) is the gap on 2,302 continuations, mean gap **7,758 tokens** per continuation.

Cause (code): checkpoints land only on prompt-path positions — the `--prompt-cache-every 16384`
cadence and the boundary kinds — so the deepest checkpoint a park publishes sits BEFORE the
generated tail. Every continuation re-reads that tail at 9.6–16.6 ms/token.

`STRATA_GEN_ANCHOR=1` captures one extra checkpoint at T = the conversation's full length, at the
verified complete-request boundary. The next park publishes `meta.anchor = T`, and the
continuation resumes at T: **tail re-read 0**.
- code: `src/program/generate.cpp:23132-23195` (round 13), gate helper in
  `include/strata/program/conv_cache.hpp:127-166`
- worktree: `/mnt/srcds/Strata-wt-helper-ipc` @ `f784d47c19`
- **verified present in the prod binary**: `strings` on
  `run/candidate-pin-20261201-upstream-ports/rpcw-hip/strata` finds `STRATA_GEN_ANCHOR`,
  `STRATA_GEN_ANCHOR_MIN_TOKENS` and the engaged boot line. No rebuild is needed.

## 2. Where the prod env block lives (item 1)

| what | file:line |
| --- | --- |
| live launcher (PID 517207) | `launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh` |
| **engine env block (authoritative)** | `prod-config-champion-20261201-ports.json:79-115`, `"env"` — **`:107` `"STRATA_GEN_ANCHOR": "0"`** |
| server argv (names the config) | launcher `:142` |
| supervisor state | `run/prod-swift15-f16kv-mixed-supervisor.json` |

The launcher does not carry the engine's settings: it starts `serve/server.py` with `--config`, and
`serve/server.py` `child_env()` (`:4522`, the merge at `:4534`) applies `cfg["env"]` **after** the inherited
environment, so **the config's `env` block wins**. That is why the arm changes the config, not only
an `export` in the launcher.

## 3. The gate value: STRATA_GEN_ANCHOR_MIN_TOKENS = 16384 (item 2)

Derivation:
1. Code default is **32768** (`conv_cache.hpp:139-145`; absent/0/garbage → 32768, clamp 1024..1048576).
2. The regression it guards (documented in code, `conv_cache.hpp:134-137` and
   `generate.cpp:23147-23150`; measured in `journal/serving-tg-reeval-split-retest-2026-11-11.md`
   round 15): the anchor **collapses small-context warm TG, 80-111 → 29-44 tok/s at 2k**; it
   **wins long-ctx warm TG, 81 → 95 tok/s at 142-160k** (round 16, `:2203-2240`). Note: the phrase
   "docs state it" in the task brief does not match the tree — `docs/DETAILS.md` has no
   `STRATA_GEN_ANCHOR` entry at all; the regression is stated in the code comments and the journal.
3. Prod traffic (`bench/fault-va/out/prompt-splits-20261207.txt`, 2,564 rows):
   - below 16,384: 477 requests (18.6%), 0.86% of all prompt tokens, mean generation 38–459 tokens
   - **the 8,192–32,768 band is 15.4% of requests and carries 13.2% of all read**
   - at/above 16,384: 81.4% of requests, 96.6% of read, mean generation ≥ 1,047 tokens
   - the tail the anchor saves is 3.34 M tokens at 16384 vs 3.06 M at 32768 — 8.3% more, and the
     difference is exactly the band that actually re-reads (8k-32k read fraction 0.40-0.48).

**Choice: 16384.** It anchors the 8,192–32,768 band — real, frequently re-read prod traffic — while
every request it exempts is small enough that the anchor saves ≤ ~459 tokens (a few seconds at
9.6–16.6 ms/token) and costs a warm-TG collapse that can be 2-4x. 32768 (the code default) leaves
13.2% of all read unanchored for a saving of a few thousand tokens. 16384 keeps the whole prod
conversation range (30k-230k) anchored.

Residual risk, stated plainly: the measured regression is at 2k and the measured win at 142k. No
measurement exists at 8k-32k. The band is included because its re-read is real and large; the
verification below measures it and rollback is one boot.

## 4. What was armed (item 3)

| file | status |
| --- | --- |
| `prod-config-champion-20261201-ports-anchor-armed.json` | new; byte-identical to the live config except `STRATA_GEN_ANCHOR "0"→"1"` and a new adjacent `"STRATA_GEN_ANCHOR_MIN_TOKENS": "16384"` (35 → 36 env keys, key order preserved) |
| `launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed-anchor-armed.sh` | new, mode 755; byte-identical to the live launcher except a 10-line provenance header, the two matching `export`s, and `CONFIG` default → the armed config. `bash -n` passes |
| `bench/fault-va/out/arm_gen_anchor_20261207.py` | the generator; idempotent, self-verifying (JSON round-trip + exact diff assertions). Re-run it if the live files move |
| `bench/fault-va/out/prompt-splits-20261207.txt` | the 2,564-row traffic extract behind §3 |
| `bench/fault-va/out/champion-clean-20261207.log` | `tr -d '\0'` copy of the champion log (the raw one has null bytes) |

The live launcher and the live config are untouched. The armed launcher passes the same port and
socket guards, so the supervisor's `--launcher` path is the only thing that decides which file runs.

## 5. Cost: one extra checkpoint per conversation (item 4)

| question | answer |
| --- | --- |
| does it break the 512 MiB park budget? | **No.** `--conversation-cache-ram-mib 512` (docs/DETAILS.md:732) is the ceiling for **parked snapshots** (snapshot + retained K/V). Checkpoints are not priced there — they are their own chain, gated by `ckpt_ram_room` against MemAvailable and `--conversation-cache-min-free-mib`. Prod already logs 1,743 `parked to disk only (… over the 512 MiB RAM ceiling)` in the champion log, i.e. parks are disk-only by design and the anchor does not change that |
| does it consume a rung slot? | **Yes — it is one of the same 6.** `checkpoint_at` pushes into `checks` and evicts while `size() > o.prompt_cache` (`generate.cpp:15391-15394`, loop to `:15416`). The anchor is not an extra tier |
| what gets evicted? | prod runs `--prompt-cache-spread`, so `spread_victim` (`conv_cache.hpp:103-120`) drops the checkpoint whose removal leaves the smallest gap. Checkpoints sit at 16,384 + k·16,384; an anchor at T is a very short gap at the tail, so the geometric thinning keeps the ladder and drops the least useful neighbour |
| RAM per anchor | one fixed-size running state, ~118 MB (the same bytes every 16k checkpoint holds; no K/V copied — the cells stay in the pools and stream at park) |
| honest caveat | **If a conversation's chain is full (6 rungs) the anchor evicts one rung.** At T ≥ 100k that costs one mid-chain resume point; the spread rule makes it the cheapest one, and the anchor saves the whole generated tail (mean 1,330, p90 3,368 tokens) on the next continuation. Net win, but it is a real trade, not free |

**Separate finding that limits the payoff — read before judging the window.** In the champion log
every checkpoint is `target-only`: 702 `checkpoint at … is target-only` lines, 0 `paired with the
ring`, and 206 `the pair of the checkpoint at … is lost`. A target-only anchor still moves the
resume point to T (reused rises), but the drafter's ring is rebuilt by a re-prefill of the tail
rather than restored from a pair sidecar. So expect the **reused** fraction to rise as designed
while part of the saving shows up as draft re-fill, not a pure zero. Whether an anchor at a
conversation end can legally pair at all depends on `dflash_pair_capture_ok`
(`dflash_ring.hpp:170-171`, needs `committed_end == pos`) — the fixer did **not** establish that
from disk, and it is the first thing to read in the new log (`§6.3`).

Disk headroom, flagged: `/mnt` is at 94% (61 G free) and `run/prod-staged-fix-cache` holds 6.6 G
across 4 generations. The disk tier is 24,576 MiB. An anchor adds a checkpoint to each generation's
manifest, not a new conversation file, so the growth is small — but a full disk would be a worse
outage than the re-read. Check `df -h /mnt` before the boot.

## 6. Apply, verify, roll back (item 6)

### 6.0 Launcher hazard (incident note, 2026-12-07 17:5x)

A prod restore in the P2a window fired the WRONG launcher by name proximity:
launch-prod-swift15-f16kv-dflash-w4-q4_0-mixed.sh is STALE (its own header says so,
2026-11-21) and pins v0219 (ee1f39cd), which crash-loops at weight-load (blk.0.attn_gate)
- 22 supervisor generations of downtime before the correction. Rule: the restore launcher
is whichever launcher the champion log's LAST 'engine started' boot line names - verify
that pairing BEFORE detaching any boot. For this fix that is the anchor-armed launcher
above; for rollback it is the live ud-iq3xxs launcher in section 6.6 (never the swift15 one).

## 6.1 Apply (prod-down window only; the parent does this, never the fixer)

```sh
cd /mnt/srcds/Strata
df -h /mnt | tail -1                                    # expect >= 20 G free
./stop-prod.sh                                          # supervisor via state file, then sweep
# boot through the ARMED launcher (same arguments as the live one; nothing else changes)
setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed-anchor-armed.sh \
  > logs/anchor-arm-boot-$(date +%Y%m%d-%H%M%S).out 2>&1 < /dev/null &
```

The launcher names its own engine log `logs/prod-swift15-f16kv-dflash-w4-q4_0-mixed-<date>-<pid>.log`
and records it in `run/prod-swift15-f16kv-mixed-supervisor.json` (`engine_log`). Read the new
generation's log path from there — do not guess it.

### 6.2 The boot line must appear (the knob is on)

```sh
L=$(jq -r .engine_log run/prod-swift15-f16kv-mixed-supervisor.json)
tr -d '\0' < "$L" | grep -F 'STRATA_GEN_ANCHOR=1 (P1, opt-in until the W2 parity window)'
# expect exactly one line ending: "gen-end anchors from 16384 tokens up"
```

Then one real completion must succeed before the window is called good (prod serves the subagents):

```sh
curl -s localhost:8009/v1/models | head -c 200
```

### 6.3 The anchor must actually fire (per request, after the first long turn)

```sh
tr -d '\0' < "$L" | grep -c 'STRATA_GEN_ANCHOR: anchor at'          # > 0 after a 16k+ turn
tr -d '\0' < "$L" | grep 'STRATA_GEN_ANCHOR: anchor at' | tail -5
# "tail tokens a continuation re-reads no more" is the saving; "pair captured" vs
# "not legal here, target-only" answers §5's open question.
# A refusal is expected to be rare and named:
tr -d '\0' < "$L" | grep -c 'anchor at .* skipped'                  # RAM floor refusals
```

### 6.4 The reused fraction must rise

Before (champion log, 2,565 requests): read fraction **12.08%** overall, mean gap **7,758** tokens
on continuations. After, on the new log:

```sh
tr -d '\0' < "$L" | grep -o 'prompt [0-9]* tokens = [0-9]* reused + [0-9]* read' \
  | sed 's/prompt //;s/ tokens = / /;s/ reused + / /;s/ read//' > bench/fault-va/out/anchor-splits-after.txt
python3 - <<'PY'
rows=[tuple(map(int,l.split())) for l in open('bench/fault-va/out/anchor-splits-after.txt') if len(l.split())==3]
t=sum(r[0] for r in rows); rd=sum(r[2] for r in rows)
c=[r for r in rows if r[1]>0]
print(f"requests {len(rows)} read {rd} of {t} = {100*rd/t:.2f}% (before 12.08%)")
print(f"continuations {len(c)} mean gap {sum(r[0]-r[1] for r in c)/max(1,len(c)):.0f} (before 7758)")
PY
```

Expect the read fraction to fall toward the delta-only floor and the mean gap to fall from 7,758
toward the per-turn delta. A drop of the mean gap below ~1,000 tokens is the fix working; a flat
gap means the anchor is not reaching the park (then read §6.3's pair lines).

### 6.5 Small requests must show no TG regression (the gate working)

```sh
tr -d '\0' < "$L" | grep -o 'prompt [0-9]* tokens = .*generated in [0-9]* ms ([0-9.]* tok/s)' \
  | awk '{print $2, $NF}' | tr -d '()tok/s' | awk '$1 < 16384'
```

Any request below 16,384 tokens must have logged **no** anchor line (the gate refused it), and its
decode rate must stay in the pre-change band. Before-change reference from the champion log:

```sh
tr -d '\0' < bench/fault-va/out/champion-clean-20261207.log \
  | grep -o 'prompt [0-9]* tokens = .*generated in [0-9]* ms ([0-9.]* tok/s)' \
  | awk '{print $2, $NF}' | tr -d '()tok/s' | awk '$1 < 16384' | sort -k1n | head -20
```

If a sub-16k request shows a decode collapse (the 80-111 → 29-44 signature), the gate is set too
low — raise `STRATA_GEN_ANCHOR_MIN_TOKENS` in the armed config and re-arm. That is a config edit, no
rebuild.

REGIME NOTE (2026-12-07, from the first measured AFTER-state): the 80-111 band is the
2026-11-11 warm-TG retest regime (journal/serving-tg-reeval-split-retest-2026-11-11.md round 15),
NOT this prod log's own band. On THIS log the pre-fix sub-16k decode band is 13.3-47.7 tok/s
(median 34.2) - so the correct check is against the LOG'S OWN pre-fix band, and a bare 29-44
range check would FALSE-POSITIVE on normal ~34 tok/s traffic (34 sits inside both bands). The
first AFTER-state measured identical-to-baseline (median 34.2 both) - no regression - and the
comparator to keep using is the same-file pre-fix band.

### 6.6 Rollback (one boot, no files to restore)

```sh
cd /mnt/srcds/Strata && ./stop-prod.sh
setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh \
  > logs/anchor-rollback-$(date +%Y%m%d-%H%M%S).out 2>&1 < /dev/null &
```

The live launcher and the live config were never modified, so rollback is booting the old file.
`STRATA_GEN_ANCHOR=0` is already in the live config, so nothing else can keep the anchor on.
Confirm with `tr -d '\0' < "$L" | grep -c STRATA_GEN_ANCHOR` → 0.

## 7. Cosmetic fix (item 5) — LANDED, server-side

The misread line is emitted by **serve/server.py**, not the engine:
`serve/server.py:6371-6372`, `Service._progress`, `done = f"{pr[0]:,} of {pr[1]:,}"` then
`"[strata] reading the prompt: {done} tokens, {el:.0f} s so far"`. `pr` is
`(position reached, prompt tokens)` from the engine's `PP` lines (`server.py:1258`), so a reused
prefix makes the first number a **position**, not a count of tokens read. The engine's own
`progress_at(...)` lines (`generate.cpp:15518`, `20019`, `20074`, `20163`) carry no "X of Y".

Change made in the **main checkout** (not the pinned prod copy), minimal and shape-preserving:

```
-            print(f"[strata] reading the prompt: {done} tokens, {el:.0f} s so far", flush=True)
+            total = pr[1] if pr and pr[1] else (s.get("prompt_tokens") or 0)
+            split = f", {self.reused:,} reused, {max(0, total - self.reused):,} to read" if self.reused else ""
+            print(f"[strata] reading the prompt: {done} tokens{split}, {el:.0f} s so far", flush=True)
```

Result: `reading the prompt: 147,250 of 147,250 tokens, 141,616 reused, 5,634 to read, 12 s so far`.
The `N of M tokens` shape is kept deliberately: `tools/mixed_gpu/pair_supervisor.py:40`
`READ_TICK = re.compile(r"reading the prompt: ([0-9,]+ of [0-9,]+) tokens")` drives prod's stall
detector, and `tools/mixed_gpu/run_acceptance.py:88` matches the marker prefix. Both still match
(checked against the new string). `python3 -m py_compile serve/server.py` passes.

It reaches prod at the next server restart that uses the main checkout's `serve/`. Prod runs the
pinned copy `run/port0218-server/serve/server.py`, which is a **different file** and was not
touched: the line there is unchanged. If the operator wants the wording live sooner, the pinned copy
needs the same 3-line edit (it is at `:6639`) — that is a separate, deliberate decision, not part of
this arm.

## 8. What was not done

- no boot, no GPU work, no touch of `:8009` or its processes
- no engine rebuild (the anchor is already in the prod binary — `strings`-verified)
- no edit of the live launcher or the live config
- no worktree commit (nothing engine-side changed)
- the 8k-32k band's TG behaviour is **not measured**; §6.5 is the measurement that settles it