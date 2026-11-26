# W4 2x2 (engine x server) — bootability preflight, static recon only

**Date:** 2026-11-24 · **Branch:** `recovery-startup-watchdog` · **Lane:** fixer, CPU-only recon
**Prod:** serving on :8009 throughout (`run/prod-swift15-f16kv-mixed-supervisor.json`, sup 2674775,
server 2675584). Nothing was stopped, booted, signalled or GPU-touched.
**Writes:** none intended. One mistake, reverted (see section 7). No push.

Question this answers: the contract requires W4 bootability to be **pre-flighted at harness-prep**,
because a cell that cannot boot must be *recorded*, not discovered inside an operator window.

---

## 1. Verdict summary

| cell | engine | server | helper | config base | boots | bootable (argv) | bootable (full) |
|---|---|---|---|---|---|---|---|
| A-engine + B-server | fork `4b8251e9` | port `run/port0218-server` | **A** `9d16742d` | A's (`prod-config-ud-iq3xxs-...`) | 2 | **yes** | **unproven** |
| B-engine + A-server | port `15d330ea` | fork `v0215` | **B** `58c3ae02` | B's (`prod-config-port0218-nohuge.json`) | 2 | **yes** | **unproven** |

"argv yes" is settled statically (section 2). "full unproven" is deliberate: runtime protocol
negotiation (helper hello, GEN/DONE line handling, drafting chooser) cannot be settled by reading,
only by one boot.

Exactly **one** blocker stops the window from producing a usable number at all, and it is not
bootability - it is the TG floor vs the model's EOS (section 4). It applies to every W4 arm equally.

---

## 2. Task 1 - bootability preflight

### 2a. Does the fork server (v0215) accept a PORT-engine `exe`?

**Yes, statically.** No capability gate, no version check, no arg injection would reject it:

- The engine argv is `cfg["args"]` plus only *additive* rules (`v0215/serve/server.py:3903`
  `engine_args`): `--layer-split` (3976), `--split-skip-if-fits` (3979), `--vision` (3968),
  `--vram-elastic`/`--vram-segment-mib` (3983/3986), `parallel_args` (3987), `pool_cores_args`
  (3988), `expert_helper_args` (3989). **None inspects which engine it is.**
- `exe` goes straight to the spawn: `[exe, "--serve", *args]` (`v0215/serve/server.py:1302`).
- The only engine-content probes are opt-in and graceful: `effort_end_args` greps for
  `--tail-role-token` and falls back with a message if absent (`v0215/serve/server.py:3764-3773`),
  reached only when `cfg["effort_position"] == "end"`, which the frozen config never sets;
  `drafting.engine_form` reads the binary for a vocabulary form and returns None when it cannot
  tell (`strata_control/drafting.py:453-479`).
- `--conversation-spill-mib` is **not referenced at all** in the v0215 tree
  (`grep -rn 'conversation.spill' v0215/serve v0215/strata_control` -> no hits). The server never
  adds it; it only forwards what the config carries.

So the fork server feeds the port engine whatever config it is given. The real constraint runs the
other way: a port config must not reach the fork engine, which is why the cell uses **A's config**.

### 2b. Does the port server accept the FORK engine - and is `spill_flag: False` enough?

**Yes, and yes.** Where the args come from:

- `run/port0218-server/serve/server.py:3589` `engine_args` -> `args = list(cfg["args"])`
  (3596-3597), then the same additive rules (3676 `--layer-split`, 3695 `expert_helper_args`,
  3696 `draft_costs_args`/`learned_profile_args`), spawned at `server.py:913`.
- Three port-only additions are **inert for this tuple**: `user_args.capture` (3612) returns
  nothing because neither frozen base config carries `user_args` or `args_written` (verified);
  `draft_costs_args` (3702) only fires on `draft_costs: true` or Metal
  (`DRAFT_COSTS_DEFAULT_PLATFORMS = ("darwin",)`, `server_parts/engines.py:945`);
  `hy4_kind.is_hy4` (3595) is false for a path ending `rpcw-hip/strata`.
- **`spill_flag: False` handles it.** `port_ab_configs.derive` (296-298):
  `if spec["spill_flag"]: set_arg(... "--conversation-spill-mib" ...) else: ensure_absent(args,
  "--conversation-spill-mib", ...)`. A cell using **A's config** with the **port server** emits no
  spill flag at all, and the port server never invents one. The flag is never in A's config to
  begin with - stronger than the contract assumed.

**Proof, executed (not read).** I imported each tree's real `engine_args` and compared the emitted
argv for both cross cells:

| cell | engine | server | emitted flags | unknown to the engine |
|---|---|---|---|---|
| A+port | fork | `run/port0218-server` | 42 | **none** |
| B+v0215 | port | `v0215` | 43 (`--conversation-spill-mib 0`) | **none** |

Checked against each engine binary's exact `--flag` literals (218 fork / 226 port) - same result as
`port_ab_preflight.py` (`A-engine+B-server: bootable`, `B-engine+A-server: bootable`), plus the
hazard case (A-engine+B-server with **B's tuple verbatim**) -> `refuses-at-argv
['--conversation-spill-mib']`. An unknown flag is a hard exit 2 in both engines
(`src/program/generate.cpp:4348-4353` at 564e1dbbea, `:4728-4733` port), so that hazard is real and
the per-engine config is what avoids it.

Two checks the shipped preflight does **not** do:

- **argv is byte-identical between servers for the same config**, both cells, with announce True
  and False. The server swap does not change the engine command line.
- **The child env differs in exactly one variable**: the port server sets `STRATA_ROUTE_TAIL_SKIP=0`
  (`server.py:3905` `speed_switches.engine_env_defaults`) and v0215 does not (v0215's
  `speed_switches.py` has no such function). A real cross-cell confound - section 5, item 4.

### 2c. Helper pairing

The helper is an **engine** peer, not a server peer. **No server code speaks the helper wire:**
`grep -rn 'kMagic|kProtoVersion|STHH|kHello|expert_helper_protocol|sock.connect'` over both `serve/`
trees returns nothing; the servers only forward `expert_helper_socket` into argv (`v0215:3993`,
port `server_parts/engines.py:872`). So "port server <-> fork helper" is a category error - the
server never talks to the helper. What matters is engine <-> helper.

Both helpers and both engines are on **the same wire**: `kProtoVersion = 2`, feature bits 0..7 and
`kHelloWantReplyRing` are identical in this repo HEAD and in `564e1dbbea`
(`include/strata/core/expert_helper_protocol.hpp:59-96`), and hello/feature negotiation is additive
both ways (a peer that does not advertise a bit is never sent that frame type;
`expert_helper_protocol.hpp:200-217`). Both pairings are protocol-legal. The version lock is a
*measurement-identity* rule (each arm carries its own build's helper so a delta is not a helper
swap), not a hard refusal - which is why the helper is keyed off the **engine arm**:

- `port_ab_configs.helper_argv(arm, paths)` uses `ARMS[arm]["helper"]`;
- `port_ab_boot_plan.build` (108) takes `work` from `ARMS[server_arm]["server_tree"]` but
  `engine`/`helper` from `ARMS[args.arm]`;
- the boot record writes both, and `--check` compares the leg engine sha to the arm pin and the boot
  (`port_ab_legs.engine_identity_problems`).

**Required pairing:** A-engine cell -> helper `9d16742d`; B-engine cell -> helper `58c3ae02`. Today's
`--server-arm` plumbing already does exactly this.

**One gap:** the helper sha is recorded per boot but **never gate-compared** (`grep -n 'helper_sha'
port_ab_legs.py` -> nothing). A silent-attribution hole; not a blocker. One line in `boot_checks`
would close it.

---

## 3. Task 2 - does the harness already support a W4 cell?

**Yes, end to end, and it produces the right exe/server/helper for both cross cells.**

| piece | where | what it does |
|---|---|---|
| cell spec | `port_ab_legs.schedule` 120-127 | W4 emits 4 rows: (A,r1->srv B), (B,r1->srv A), (B,r2->srv A), (A,r2->srv B) |
| boot arg | `port_ab_boot.sh:95` `--server-arm` | `SERVER_ARM` defaults to `ARM`, validated at 108 |
| server tree | `port_ab_boot_plan.py:108` | `work = ARMS[server_arm]["server_tree"]` -> `P_WORK`; `boot.sh:69` `cd "$P_WORK"` |
| boot record | `boot_plan.record` 153,158 | writes `server_arm` + `server_tree` |
| manifest entry | `port_ab_prepare.prepare_configs` 167-169 | writes `server_arm` and `cell` per config |
| key | `port_ab_configs.boot_key` | `W4-A-dec-r1` ... (arm = the engine) |
| derive | `port_ab_configs.derive` | exe from `ARMS[arm]`, cwd from `ARMS[arm]["server_tree"]` |

Verified live: `port-ab-manifest.json` already pins all four W4 configs, `--verify` is **OK**,
`derive()` reproduces every pin (0 drift), and `--runbook W4` prints the four correct
boot+leg+stop triples.

**What is missing / wrong:** three things, none of which blocks a boot.

1. **`port_ab_stop.sh:108` does not know arm B's engine.** The quiet-sweep case matches only
   `run/fsclamp-bin/rpcw-hip/strata` and `run/port0218-bin/rpcw-hip/strata`, but arm B is now
   `run/port0218-nohuge-bin/rpcw-hip/strata` (`port_ab_configs.py:58`). The per-pid diagnostic is
   dead for every B boot; the socket test on the next line still catches it, so the stop does not
   falsely report QUIET. Fix: add the nohuge path (or derive it from `port_ab_configs.ARMS`).
2. **The cross-cell server tree is never gate-checked.** `--check` compares the *engine* sha against
   the arm pin and the boot record, but nothing compares the *running server tree* to the cell's
   intended server. A cell booted with the wrong `--server-arm` would pass every gate and be
   reported as the other cell. The boot record carries `server_tree`, so this is a 3-line gate.
3. **`port_ab_legs.URL` is hard-coded to `:8009`** (39-40) while trials belong on `:8019`. `--port`
   moves the config's port but not the leg URL, so a trial-port W4 would boot on 8019 and fire its
   legs at prod. For W4 on 8009 (prod down) this is correct as-is.

---

## 4. THE BLOCKER - W4's TG metric cannot be measured by this model shape

W4's gate metric is `gen_tps` (`port_ab_contract.py:424`), and its only leg is `dec144k` with kind
`tg` (132), cap 1,024 (133). `claims_tg` is true because `gen_tokens = 1024 >=
TG_CLAIM_MIN_GENERATED = 1000` (163, 182-184). So `--check` demands **>= 1,000 generated tokens**.

The model does not generate 1,000 tokens on this shape. Measured, from the existing records:

| leg | generated | gen_tps | gates as |
|---|---|---|---|
| W2-A-dec-r0/r1/r2 `dec144k` | **513** | 30.1 | `ctx` (FAIL) |
| W2-B-dec-r0/r1/r2 `dec144k` | **512** | 32.0 | `ctx` (FAIL) |
| W3-B-pp-r0/r1/r2 `pp239k` | **518** | 35.6 | `ctx` (FAIL) |
| W3p-B-pp-r2 (prod shape, thinking **on**) | **1536** | 32.5 | `rg` (pass) |

The cap is 1,024 but generation stops at **~512-518** on the thinking-off template: the model hits
EOS. That is the effect W3p was created for (its docstring: "the model ends its reply at EOS after
~518"), and W3p confirms the fix - with `reasoning_budget_tokens 2000` + thinking on, the same leg
generates 1,536. A 2,048 cap (W3p-B-pp-r2) stopped at 1,536, so raising the cap is not the answer.

**Consequence:** a W4 run as configured spends 4 boots (~1 h, plus restarting prod each way) and
then `--check W4` FAILs every leg on the TG floor, exactly as `--check W2` and `--check W3` fail
today. Proven by simulation: W2 dec144k records copied into W4 keys in a temp dir ->
`FAIL: W4-A-dec-r1/dec144k: TG leg generated 513 token(s), below the 1000-token TG floor ...`.

**Three ways out, for the operator (I recommend #2):**
1. Point W4 at W3p's `prodshape` variant (`C.WINDOWS["W4"]["config_variant"] = "prodshape"` plus
   W3p's request template). Rows gate as `rg`; the rate is prod-shaped and not poolable with any
   claim leg, which is fine for a veto-only window.
2. Re-scope W4's metric from `gen_tps` to `read_tps` (the 144k prefill rate). 144k tokens at
   ~300-320 tok/s is a real, EOS-independent measurement and `dec144k`'s first request already
   produces it. The window still answers whether the effect follows the engine or the server.
3. Raise the cap above EOS - pointless; disproven by W3p-B-pp-r2 (2,048 cap, stopped at 1,536).

---

## 5. Other obstacles, ranked

| # | obstacle | blocks window? | evidence |
|---|---|---|---|
| 1 | W4's TG floor cannot be met by `dec144k` thinking-off (~513 vs 1,000) | **YES - the number would be unusable** | section 4 |
| 2 | Cross-cell server tree is not gate-checked | no, but a mis-boot is undetectable | section 3.2 |
| 3 | `port_ab_stop.sh:108` misses arm B's `nohuge` engine path | no (socket check catches it) | section 3.1 |
| 4 | `STRATA_ROUTE_TAIL_SKIP=0` set by the port server only | **confound, not blocker** | `server.py:3905` |
| 5 | Leg URL hard-coded to `:8009` (trials belong on `:8019`) | no, if W4 runs on 8009 | `port_ab_legs.py:39-40` |
| 6 | Helper sha never gate-compared | no | `grep helper_sha port_ab_legs.py` -> nothing |
| 7 | Prerequisite 0 refuses a window while **prod serves** | **yes, operator's call** | `port_ab_prereq0.gate_verdict`; measured "serving 4 process(es) alive ... REFUSED" |

On #4: the engine's own default for an unset `STRATA_ROUTE_TAIL_SKIP` is rank 7 on gfx12/CUDA only
(`decode_defaults_arch_ok`, `generate.cpp:2938-2949` -> `gfx1200/gfx1201`), and this box is
**gfx906**, where the default path is already off. Behaviour is therefore identical on both cells,
but the engine env record differs, and on a helper rig the skip is suspended anyway
(`include/strata/core/tail_skip.hpp:39-45`; observed in W1-A's log: `STRATA_ROUTE_TAIL_SKIP=7 is
suspended: a helper expert tier is registered`). I would still freeze it in both configs' `env`
(`STRATA_ROUTE_TAIL_SKIP: "0"`) so the cross cells differ in the server tree and nothing else.

On #7: prerequisite 0 also reports `MemAvailable` 11.68-13.9 GiB against a 15 GiB floor under the
current desktop load, so even with prod down the memory gate may refuse. That is the operator's
environment, not a harness defect.

---

## 6. The two commands per cell, as composed today

Cell **A-engine + B-server**:
```
bench/ab-v0210/rpcprof/port_ab_boot.sh W4 A dec 1 --server-arm B
python3 bench/ab-v0210/rpcprof/port_ab_legs.py --window W4 --arm A --boot dec --rep 1 --shape dec144k --run
bench/ab-v0210/rpcprof/port_ab_stop.sh W4 A dec 1
```
Cell **B-engine + A-server** (and `r2` likewise):
```
bench/ab-v0210/rpcprof/port_ab_boot.sh W4 B dec 1 --server-arm A
python3 bench/ab-v0210/rpcprof/port_ab_legs.py --window W4 --arm B --boot dec --rep 1 --shape dec144k --run
bench/ab-v0210/rpcprof/port_ab_stop.sh W4 B dec 1
```
Frozen interleave: `A-r1 -> B-r1 -> B-r2 -> A-r2` (`--runbook W4` confirms these exact lines).

---

## 7. What I did wrong (recorded, corrected)

I ran `port_ab_legs.py --check W2` against the real `out/` tree. `check()` **writes**
`boots/<key>.evidence.json` as a side effect (`write_boot_evidence`), so it rewrote 12 tracked
evidence files (page-cache/majfault timestamps) inside the read-only zone. I reverted with
`git checkout -- bench/ab-v0210/rpcprof/out`; `git diff` over that tree is now empty and the files
are byte-identical to HEAD. Every later `--check` ran against a `/tmp/opencode` copy.

Lesson for the next agent: **`--check` is not read-only.** Point `--out-dir` at a copy.

---

## 8. What would settle the "unproven" rows

One boot of each cross cell (prod down, operator-gated), then from the boot log:

- `engine started:` line -> argv as actually launched (should match the static argv exactly);
- `READY <ctx> stop` from each engine. The port one may add `hold holdb`; v0215 parses `f[1]` and
  looks for `stop` only (`v0215/serve/server.py:1332-1336`) and the port server reads `hold`/`holdb`
  (`:948-949`), so **neither server breaks on the other's READY**;
- `expert-helper: N rows on ...` inside the frozen band (3,430-3,970 rows / 6.55-6.90 GiB);
- one `strata serve: prompt ...` judge line, and the generated count that decides section 4.

---

## 9. Re-checked after the parent's W2 gate commit (d9a4351c89, 20:31)

The parent committed `[Benchmark] W2 gate fixes` while this recon ran. Re-verified against the new
HEAD, CPU-only, no boots:

- `port_ab_prepare.py --verify` -> **OK** (manifest, all pins, all 8 windows);
- `schedule('W4')` unchanged: (A,1,srv B), (B,1,srv A), (B,2,srv A), (A,2,srv B);
- `WINDOWS['W4']['gate_metric']` still `gen_tps`, `config_variant` still None -> **the section-4
  blocker is untouched**;
- `port_ab_preflight.py` -> same four bootable cells + the verbatim-port-tuple refusal.

So every finding above still holds on current HEAD. The section-4 blocker is the one thing that
needs an operator decision before W4 can produce a number.
