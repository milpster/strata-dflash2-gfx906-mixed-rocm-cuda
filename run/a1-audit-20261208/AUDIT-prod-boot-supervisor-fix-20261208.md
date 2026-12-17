# AUDIT — prod boot of the pair-supervisor fix, 2026-12-08 21:45:41

Scope: verify the delegated boot-lane report against the files and logs of that boot.
Method: file/log reading only. No GPU work, no boots, no signals, no requests to :8009,
no prod state writes. Evidence read 2026-12-08 ~22:14. Engine logs read through `tr -d '\0'`.
Log paths are relative to /mnt/srcds/Strata.

## Verdict per claim

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Boot 21:45:41, latest boot | **CONFIRMED** | `logs/deploy-supervisor-fix-boot.log:1` names engine log `...-20261208-214541-9271.log`; state `timestamp` 1796762741.798842 = 21:45:41.799 (run/prod-swift15-f16kv-mixed-supervisor.json); process start times 21:45:40-43; no engine log or supervisor event newer than this boot |
| 2 | Supervisor executes the patched file | **CONFIRMED** | script mtime 2026-12-08 21:06:46.210 (−39 min from start); pid 9240 started 21:45:40; `/proc/9240/cmdline` = `/mnt/srcds/Strata/tools/mixed_gpu/pair_supervisor.py`; launcher `ROOT=/mnt/srcds/Strata` (launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh:20) and exec at :75; file committed 26871a8e73 21:08:44, working tree clean |
| 3 | Launcher md5 47fd88c5e854a06e71952d408479c6b1 | **CONFIRMED (value)** | `md5sum` of the running launcher reproduces exactly; launcher mtime 2026-12-07 21:34:43 (unchanged across the boot) |
| 3b | "launcher checksum gate matched" | **REFUTED as a mechanism** | the launcher has **no checksum gate**: its only refusal checks are port 8009 and socket existence (launcher:84-86). `logs/deploy-supervisor-fix-boot.log` is 239 B and holds only the start line — no gate output was logged. The md5 is a correct externally recorded value, not a boot-time check |
| 4 | Supervisor state `attached`, generation 1, reason null | **CONFIRMED** | run/prod-swift15-f16kv-mixed-supervisor.json: `state` attached, `generation` 1, no `reason` key; `attached_at` 21:47:18.027 |
| 5 | Pids 9240 / 9271 / 10223 / 11750 / 9334 | **CONFIRMED** | all five alive at read time with start times 21:45:40-43; state file lists the same tuple; engine log header and engine stderr line 74237 agree |
| 6 | cmdline carries `--stall-timeout 600 --startup-timeout 900` | **CONFIRMED** | `/proc/9240/cmdline`; launcher:79-80. **Caveat:** 600 s is NOT evidence of the fix — the launcher is unchanged since 2026-12-07 21:34 and the pre-fix event at 19:49:47 already fired at 600 s |
| 7 | Engine sha256 76fdc2f4…346ba | **CONFIRMED** | `sha256sum` of `/proc/11750/exe` → run/candidate-pin-20261209-anchorfix-k1/rpcw-hip/strata; engine stderr `[strata] 2026-12-08 21:45:44 engine started: <same path>` (engine-prod-champion-20261129.log:74237) |
| 8 | `DONE = re.compile(r"^\[strata\] done: ")` at :45 | **CONFIRMED** | tools/mixed_gpu/pair_supervisor.py:45, byte-identical to the claim |
| 9 | Pre-fix supervisor 409512 gone | **CONFIRMED (absence)** | `ps -p 409512` returns no row; no matching process in the tuple |
| 10 | Downtime 6 min 01 s | **CONFIRMED** | stop 21:41:50 (events.log last line, mtime 21:41:50.630); boot 21:45:41; first 200 = `run/step2-completion.json` `created` 1796762870 = **21:47:51.0**; 21:41:50→21:47:51 = **361 s** |

## Check 6 — new problems during that boot

| Item | Result | Evidence |
|---|---|---|
| Engine restarts | none | one `engine started` line at 21:45:44; engine log has a single run |
| Supervisor recovery | none | events.log ends at 21:41:50; no event after the boot; state still generation 1 |
| Helper fill | completed to its cap | helper log: `filled 3934 slots (7.32 GiB)`, `fill stopped: fill-mib; device free now 67 MiB of 7842 MiB` — the pre-set 7500 MiB cap, i.e. by design, but the helper card is left with **67 MiB free** |
| Engine init | clean | `ready: http://127.0.0.1:8009/v1 ... context 262144`; 282 MiB VRAM free note; expert cache 91.1-95.2 % hit |
| Probes | 3 requests, all `finish_reason: length` | step2/step3-req1/req2 used max_tokens 16/8/8, so they return no answer text — expected for the probe shape, not a fault |
| Config errors | none seen | launcher and server.py agree on prod-config-20261208-park-gain-60000-ram-2048-armed.json |

## Check 7 — what would make "fix is live" unsafe

1. **The boot proves the code is loaded, not that the bug is cured.** Runtime after boot was ~7 min (last write 21:52:35) with 3 short requests that all printed `[strata] done:`. The failure the fix targets (19:49:47 `prompt read stalled at 53 of 58 tokens for 600s`) happened inside a 192k-token-context generation (see the 194950 log tail), a shape this boot never exercised. No post-fix reproduction exists.
2. **The 600 s watchdog value is old.** Only the `DONE` disarm is new. Anyone citing 600 as "the fix" is misreading it (launcher unchanged since 2026-12-07; pre-fix event already at 600 s).
3. **No generation restarted on its own**, so nothing contradicts the fix — but also nothing yet validates it beyond a clean load.
4. **Stale provenance comment.** Launcher:30-31 still names engine sha256 `d534e72a7369…` and helper `strata-expert-helper-patient` `553f3bf48219…`, while the running binaries come from `run/candidate-pin-20261209-anchorfix-k1` (engine 76fdc2f4…). The comment is out of date; a future audit that trusts it would draw the wrong binary identity. Intent of running the anchorfix candidate pin on prod is not verified here.
5. **"Launcher checksum gate" does not exist** (see 3b). The safety of the boot rested on an operator-run md5 comparison, which was correct, but nothing enforces it on the next boot.

## Record quality

The pids and checksum claims are verifiable **now** because the supervisor and its children were never replaced: same start times, same tuple, `/proc` paths resolve. No claim needed an "unverifiable after replacement" caveat except the nonexistent gate output, which no log ever contained.

## Bottom line

Every numeric claim in the delegated report is reproducible from files or live `/proc`. One wording claim ("launcher checksum gate") is wrong in kind: the value is right, the gate does not exist. The boot is real, latest, patched, and clean — but it is evidence of a correct start, not of a cured stall.

PROD BOOT EVIDENCE: PARTLY CONFIRMED — all values confirmed; the "checksum gate" is a recorded md5, not an enforced gate, and the fix's effect on the stall is not demonstrated by this boot.
