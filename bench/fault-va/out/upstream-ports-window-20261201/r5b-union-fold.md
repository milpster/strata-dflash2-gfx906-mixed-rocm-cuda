# R5b union fold record — fold the live 0.2.18 hand-drift into the ports-union base

Base: `git show dcc35064f4:serve/server.py` (668,104 B) = the promoted ports tuple (engine 6e2b48f4; port branch `fixer/upstream-ports-20261130`; G1 456/456; G3 byte-identical).
Live: `/mnt/srcds/Strata/run/port0218-server/serve/server.py` (572,054 B) = 0.2.18 port + hand fixes since 2026-11-23.
Diff: `/tmp/opencode/r5b/union-vs-live.diff` — 339 hunks, 3,144 UNION-only / 1,328 live-only. Drift walker (`r5b-drift-walker.py`): 28 candidate hunks across the classified inventory.
Deliverable: `union-server.py` (682,448 B, folded) + companion `expert_heat.py` (3,402 B). Branch `fixer/residual-separating-20261128`, NO push. Deploy is parent-side.

Legend: [M] measured on disk this session (file read / py_compile / grep). [D] derived (from the brief / parent-verified, not independently probed — engine off-limits).

## Per-feature table

| Feature | Verdict | UNION-side fold site(s) | Evidence |
|---|---|---|---|
| #6055 EngineClosing / drain | FOLDED (8 hunks + class) | `EngineClosing(EngineDied)` class (base is monolithic, has none); `self.closing` init + `close()` mark; `_raise_if_closed_under` + 2 call sites (solo end, batched BDONE); `_send` + direct-write ValueError→EngineClosing guards (wline hoisted so a bad id stays the request's own ValueError); `begin_drain` else-branch (no `--shutdown-timeout`). UNION `begin_drain` (5278) + timeout call (10801) pre-existing — not re-added | [M] live 1038,1481-84,1623-29,2303-04,2360,2594-96,2941-43,8994-97 |
| #4622 undeclared_tool_calls | FOLDED (3 hunks + 2 inlined helpers) | `self.undeclared_tool_calls="text"` init; `_run` `declared` list; `deferred=deferred or ...=="call"` at the one `parser_cls` site; rejected-block closest-declared loop; inlined `closest_declared` + `undeclared_tool_calls_setting` (live keeps them in `server_parts/{core,http_api}.py`; the union is monolithic) + `svc.undeclared_tool_calls=...` wiring | [M] live 4137,5520,6127-36; helper defs live core.py:197, http_api.py:803 |
| #6081 conversation-cache metrics | FOLDED (2 hunks) | `ConvCacheLog` SKIP+REASONS class regexes; `refused/refused_total/last_refused` in `reset`; `poll()` refused deep-copy; `_refused` helper; `_poll` put()+SKIP reason block; `prometheus()` parked/parks/restores/evictions rows + `conversation_cache_refused_total{reason}` | [M] live 623-29,5046-57; UNION ConvCacheLog (940) had none of the refused keys |
| #5723 expert-heat endpoint | FOLDED (1 hunk + companion) | `from serve import expert_heat`; `/api/expert-heat` route (before GET `/settings`) → `self._json(*expert_heat.view(cfg))`. Companion `serve/expert_heat.py` (stdlib-only imports) copied into the deliverable dir — the port worktree's `serve/` has NO `expert_heat.py`; the deploy needs BOTH files | [M] live 324,7125-32; worktree serve/ expert_heat.py absent |
| #4636 gen tracking | FOLDED (3 extras; RESUME SKIPPED-superseded) | status `live` dict `reused` gauge row; status `engine` block `"gen"`; history record `"gen"`. RESUME parse SKIPPED — UNION base already sets `self.reused = int(...)` (3110-14) | [M] extras live 4966-67,4992-95,6008; [M] skip = base 3110-14 |
| #5987 GpuBusy reason | FOLDED (2 hunks + 3 inlined helpers) | `before_load` run: `stdout/stderr=PIPE` + `hook_echo`; `reason = hook_reason(...)`; strict 503 → `GpuBusy(reason or generic)`. Inlined `HOOK_REASON_MAX`/`hook_text`/`hook_reason`/`hook_echo` (live `server_parts/engines.py`; monolith) + `import unicodedata`. UNION's GpuBusy exists but was the generic-sentence-only variant | [M] live 4580-96,4605-08; helper defs live engines.py:108-152 |
| #5755 vision reader restart | FOLDED (2 hunks) | `_ensure_dir(self) -> bool` (was `-> None`) + docstring; `encode()` restarts the reader whose `cwd` is the removed folder (`if self._ensure_dir() and self.alive(): self.restart()`). UNION `_ensure_dir` existed (3621) but returned None | [M] live 3086-95,3417-19 |
| #6203 user_args merge | FOLDED (1 hunk) | `mine = user_args.capture(cfg)` + merge at start (UNION merged only the stored `cfg["user_args"]`); `shaped` carries `"user_args": mine` so `drafting.apply` sees the captured list. `user_args.capture` exists in the campaign tree (`strata_control/user_args.py:92`) | [M] live 3610-14,3619; base stored-only merge 4134-35 |
| can_hold / can_hold_batch | FOLDED (3 hunks, inert-with-this-engine) | `__init__` `can_hold`/`can_hold_batch`; READY `"hold" in f[2:]`/`"holdb" in f[2:]`; `hold_end` guard (`_run`, gated on can_hold + batch/holdb + not split/hy4). Inert: engine advertises no holdb, so can_hold stays False [D]. NOT folded: the live's `HOLD_KEY`/`pass_sampling` consumer — it REPLACES the campaign `generate(prompt,...,sampling,...)` call and was outside the 28-hunk drift set → UNION wins | [M] live 860-61,948-49,5679-87 |
| BDONE read=/drafts= | FOLDED (loop); decode_ms SKIPPED-conflict | `_apply_bdone` `for tok in f[5:]` loop: `read=<ms>`→prompt_ms, `drafts=a:b`→drafts_offered/accepted (#5890). SKIPPED: the live's `admission_ms` rewrite of the UNION's `"decode_ms": float(f[4])` — a conflict on a campaign line → UNION wins (kept) | [M] live 1666-81; UNION `_apply_bdone` 2214-16 decode_ms line kept |
| #5787 robustness trio | FOLDED (minimal inline carry, operator round 2) | three stdlib-only helpers inlined at union 10387-10433, before `def main()`: `quiet_crash_env` (sets GGML_NO_BACKTRACE=1 in os.environ unless already there or the STRATA_BACKTRACE developer switch is on), `limit_own_arenas` (mallopt(-8, 2) for THIS process when MALLOC_ARENA_MAX is unset, Linux only, ctypes), `arm_faulthandler` (faulthandler.enable(all_threads=True); STRATA_NO_FAULTHANDLER=1 disarms). Armed at the top of `main()`, before the runtime lease (10441-43) — the same point as live 8352-54. os/sys/ctypes were already imported; faulthandler imports inside the body, as the live does | [M] sources read: live `serve/server_parts/http_api.py:828-850` (FAULTHANDLER_OFF=`"STRATA_NO_FAULTHANDLER"` at 825), live `strata_control/childenv.py` (664 B, full read). [M] the campaign trees still have NO `childenv.py` (the original BLOCK evidence stands) — hence inline, no import, no new file. [M] the three ran on this box: quiet_crash_env set the var, limit_own_arenas mallopt→True, arm_faulthandler→True; both guards (STRATA_BACKTRACE=1, STRATA_NO_FAULTHANDLER=1) held |

## Marker-survival check (seam intact)

Folded file counts == base `dcc35064f4` counts, exact:

| Marker | Folded | Base |
|---|---|---|
| PEER_STALL_S | 4 | 4 |
| ANSWER_RESERVE_MIN | 3 | 3 |
| FIT_MIN_ROOM | 3 | 3 |
| can_keep | 3 | 3 |

## Additivity check

Fold delta vs base (`difflib`): **+230 inserted / -21 deleted**. All 21 deleted base lines are the intended replace-sites (the old forms the drift supersedes: `_ensure_dir` signature/doc, stored-only `user_args` merge, `shaped` line, GpuBusy generic strict-raise, `_send`/`_poll`/`deferred=deferred)`/`rejected` one-liner/`prometheus` return forms). No campaign content silently removed. `python3 -m py_compile` passes at every fold.

## Commits (one per feature, bench branch, no push)

| Hash | Feature |
|---|---|
| c6613ec2ba | #6055 EngineClosing/drain |
| c0fddf5f51 | #4622 undeclared_tool_calls |
| 094b1016e8 | #6081 conversation-cache metrics |
| e2e966a5a8 | #5723 expert-heat endpoint |
| ae44b7e765 | #4636 gen tracking |
| 1a58c1c887 | #5987 GpuBusy reason |
| 0f64f9d818 | #5755 vision reader restart |
| 313aafaffe | #6203 user_args merge |
| ffacbe5a20 | can_hold/can_hold_batch + BDONE read=/drafts= |
| (this commit) | #5787 minimal inline carry — the robustness trio |

Originally blocked: #5787 (no commit in the fold round — helpers absent from the campaign tree). Carried in round 2 as a minimal inline, one commit together with this record update.

## G1 re-run (folded union, scratch detached worktree of dcc35064f4)

Scratch worktree \`/mnt/srcds/Strata-wt-r5b-scratch\` at \`dcc35064f4\`; the folded \`union-server.py\` copied over its \`serve/server.py\` + the companion \`expert_heat.py\` copied in (the base has none). Each \`python3 -m py_compile\` OK; the suite from the worktree root, \`PYTHONPATH=$PWD\` for the three serve-package files.

| gate | ran | exit |
|---|---|---|
| test_abort_sync.py | 6 | 0 OK |
| test_stop_closed_pipe.py | 5 | 0 OK |
| test_connection_deadline.py | 4 | 0 OK |
| test_ready_deadline.py | 10 | 0 OK |
| test_context_overflow.py | 6 | 0 OK |
| test_setup_amd.py | 53 | 0 OK |
| test_server.py | 372 | 0 OK (118 s) |

**G1 verdict: PASS — 456 tests, 0 failures [M].** The #6055 drain / #4622 undeclared-call / #6081 conv-cache / #5987 reason / #5755 restart folds pass the port suite unchanged; no test edited.

**G1 re-run after the #5787 minimal inline carry: PASS again — 456/456, 0 failures [M]** (same scratch-worktree method: batch-1 gates 84 tests 0 fail, test_server.py 372 in 119.4 s, exit 0; the trio verified live first on this box). No test edited.
