# Combined production window — offline repair

This package does not authorize downtime. Use PLAN for review. Execution belongs to the designated owner in a separately approved window.

## Operator command: read-only PLAN

From `/mnt/srcds/Strata`, this exact sample runs this directory's integrated `window_runner.py` and prints the ten-arm plan; the sample host label is not an attestation of the production hostname. Results are in `SAMPLE_PLAN.txt`. The same invocation is on disk as `run_read_only_ten_arm_plan.sh`, which never passes `--execute`.

```sh
W=run/pp-opt-warm-temp0-20261214/window3
A="$W/arm_boot_configs_20261217"
B="$W/combined_window_seven_arm_bindings_20261217"
E="$W/combined_window_nine_arm_integrated_20261218/query_swizzle_extension_bindings_20261218"
S=d995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2
S3=ac44ee86435001f72658d5876a2aabde11112737b62bfe9fec2154baa1308891
S7=a0fe216e61caf4acab90310a88267c16f662ffd8711dda132f238eaee8c15e35
python3 -B "$W/combined_window_nine_arm_integrated_20261218/window_runner.py" \
  --host approved-prod-host \
  --expected-live-config prod-config-fastest-on-record-6e2b48f4-9d16742d.json \
  --out run/combined-window-ten-arm-20261218-execution \
  --arm "$A/01_attention_all_off_control.config.json" "$S" \
  --arm "$A/02_selector_mode_zero_control.config.json" "$S" \
  --arm "$B/03_down_projection_default_control.graded.config.json" "$S3" \
  --arm "$A/04_simt_mode_1.config.json" "$S" \
  --arm "$A/05_simt_mode_2.config.json" "$S" \
  --arm "$B/06_down_projection_table_on.graded.config.json" "$S3" \
  --arm "$B/07_wave64.graded.config.json" "$S7" \
  --arm "$E/08_query_swizzle.graded.config.json" "$S" \
  --arm "$E/09_query_swizzle_reduce12.graded.config.json" "$S" \
  --arm "$E/10_lane_cell_on.graded.config.json" "$S"
```

Arms `01`, `02`, `04`, `05` are admitted as accepted boot bindings with a proven boot record. Arms `03`, `06`, `07`, `08`, `09`, `10` are HELD: each boot binding is a static projection only and is refused until a signed in-window qualification receipt bound to the accepted package digests and a matching `--arm-authorization` are presented. Arms `08` and `09` additionally need a request-1 per-query engagement witness in the receipt. This is the ten-arm integrated package. The seven-arm package it derives from is `../combined_window_seven_arm_integrated_20261218/`, which remains the **accepted baseline**; the frozen four-arm package is `../combined_window_runner_20261217/`, which prints a four-arm plan only.

The order is the order of `--arm`, and a dependent arm must follow the arm it depends on in the same invocation: submitting `09` without `08`, or `08` after `09`, is refused by name as `REFUSE_ARM_DEPENDENCY_ORDER` before any output is reserved and before any stop. `--execute` is the explicit execution switch, but stale trial artifacts refuse before any stop. The combined window has no aggregate duration limit or restore reserve. The former `--cutoff-hours` and `--reserve-minutes` options are no longer accepted. `--continue-on-arm-failure` is optional; a failed or unverified teardown always ends the arm series. An output `STOP` file or a catchable cancellation signal is a request to end measurements and restore, not to kill the runner. The output directory under `run/` must have an existing parent and take one of two shapes. Either it does not exist, and the runner creates it with mode `0700`. Or it already exists with mode `0700` and holds nothing except a `qualification` directory (mode `0700`) containing one or more regular receipt files for the held arms. An existing output is needed because a held arm is admitted, by reading its receipt, before the output is reserved. Any other entry, an empty `qualification` directory, a symlink at any of the three paths, or a different mode refuses the window, and so does a second run into a directory a window already used. Exit 0 means plan or success; exit 1 means window failure (see the result for whether teardown began and recovery verified); exit 2 means refusal or failed verification. An unsafe restore is a recovery hold rather than a normal exit.

## Trial binding and release status

Trial launcher: `trial-launcher.sh`, SHA-256 `49182bd4a6c2b7d82fbfdf9656533f53b31a5c553ddc4c05acd773e21aa29e32`.

Precedent: `bench/fault-va/out/residual-separating-2026-11-28/sep-trial-launcher.sh`, SHA-256 `268e7e4340433523bf251e444d253a27e80cf10f102716b00576eda375444917`. From that file: line 1 (shebang); 57–62 (port guard and trial sockets); 84–85 and 87–93 (owned child and isolated supervisor wiring); 96–97 and 99–100 (listener and socket guards); 155–168 (trial server launch, logging and peer record). The helper and runtime arguments come from `launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh:87–95,97–142`, retaining the recorded 7500-MiB helper fill default, not the precedent's 0. The trial launcher requires a pinned config and a zero startup-retry budget. Neither recorded launcher, either stop script, nor `pair_supervisor.py` was edited.

The recorded launcher is never an arm launcher. Its `STRATA_PROD_CONFIG` selects engine config only; the production socket basenames still go to the supervisor and helper at lines 47–49, 71–86, 125 and 150. The new launcher uses `run/trial-spill40.sock`, `run/trial-spill40-2.sock`, `run/trial-spill40-supervisor.json`, `run/trial-spill40.lock` and loopback HTTP 8009. Its generation events stay under trial state, not production history. The pinned source config stays untouched. The runner copies it into the arm output with only the two quoted socket values changed, checks both config keys and effective engine flags against the pinned launcher wiring, and hashes and records both config versions. Other engine argv and env values are preserved. None of the historical arm binding records authorize a production stop.

| Arm | `STRATA_SELECT_SIMT` | Engine | Admission |
|---|---|---|---|
| 01 attention all off | Absent | `d995df88`, 50,649,640 bytes | Admitted |
| 02 selector mode zero | `0` | Same | Admitted |
| 03 down projection default control | Absent | `ac44ee86`, 50,653,920 bytes | Held, qualification required |
| 04 SIMT mode 1 | `1` | `d995df88` | Admitted |
| 05 SIMT mode 2 | `2` | `d995df88` | Admitted |
| 06 down projection table on | Absent | `ac44ee86` | Held, qualification required |
| 07 wave64 | Absent | `a0fe216e`, 50,647,928 bytes | Held, qualification required |
| 08 query swizzle | Absent | `d995df88` | Held, qualification required + engagement witness |
| 09 query swizzle reduce12 | Absent | `d995df88` | Held, qualification required + engagement witness |
| 10 lane cell on | Absent | `d995df88` | Held, qualification required |

Arms `03`, `06`, `07`, `08`, `09` and `10` are **not excluded**: they are **held**, with qualification required, and none may be admitted until a signed in-window qualification receipt bound to the accepted package digests and a matching `--arm-authorization` are presented. Arm `08` and arm `09` need one further item in the receipt: a request-1 per-query engagement witness. Held means refused-by-default, not dropped: every one of the six is listed in the plan, in its window position, with its refusal reason. The arm order is set by `--arm`.

## Query-swizzle extension: how arms 08, 09 and 10 are derived

Arms `08`, `09` and `10` were never in the accepted seven-arm package. They are new static projections in this directory, in `query_swizzle_extension_bindings_20261218/`, with `release=false`, `executed=false` and `status=STATIC_PROJECTION_ONLY`. Nothing was written into the accepted package, which stays byte-identical.

The shape authority is arm 01's window boot config, `../arm_boot_configs_20261217/01_attention_all_off_control.config.json` (SHA-256 `a4abfc1a87ad267b0d56299f6036498e31227a0ef05a4d0a472bb7fb29d2851a`), **not** the old Part 3E arm files. Each new arm is that config with the minimum possible change: the relevant keys move out of `env_unset` and are set in `env`. Args, engine, sockets, caches, helper settings, `chunk_tokens` 16384, `layer_split` 30, cwd, port, host and model are unchanged. The old Part 3E files named in `run/pp-opt-isolated-20261212-nopark/arms/` are recorded only as the source of the settings under test, with their digests.

### Exact environment delta versus arm 01

Arm 01 has 43 `env` keys and 16 `env_unset` entries. Only these keys differ:

| Arm | Set in `env` (was in `env_unset`) | Left in `env_unset` | `env` count | `env_unset` count |
|---|---|---|---|---|
| 08 `08_query_swizzle` | `STRATA_ATTN_LANECELL=0`, `STRATA_GFX906_ATTN_QUERY_SWIZZLE=1`, `STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE=1` | `STRATA_GFX906_ATTN_REDUCE12`, `STRATA_GFX906_ATTN_REDUCE12_TRACE` | 46 | 13 |
| 09 `09_query_swizzle_reduce12` | the three above plus `STRATA_GFX906_ATTN_REDUCE12=1`, `STRATA_GFX906_ATTN_REDUCE12_TRACE=1` | none of these five | 48 | 11 |
| 10 `10_lane_cell_on` | `STRATA_ATTN_LANECELL=1` only | `STRATA_GFX906_ATTN_QUERY_SWIZZLE`, `..._TRACE`, `STRATA_GFX906_ATTN_REDUCE12`, `..._REDUCE12_TRACE` | 44 | 15 |

`STRATA_ATTN_LANECELL` must be `0` in arms 08 and 09, because the swizzle path requires lane-cell off (`src/kernels/cuda/qsa_decode_attn.cu:972`), and `1` in arm 10, which is the lane-cell arm. In arm 10 both swizzle keys and both reduce12 keys stay in `env_unset`, so swizzle and reduce12 are provably off, and swizzle could not run anyway with lane-cell on. No other key, value or argument differs. `admission.LANECELL_REQUIRED` holds the exact per-arm value and both the static verifier and the live proof require it exactly.

## Only three contrasts are valid

**On this hardware lane-cell defaults OFF, so arm 01 runs lane-cell off even though it never sets the key.** The reader treats an unset variable as off: `src/kernels/cuda/qsa_decode_attn.cu:919` is `return v && v[0] == '1'`. The only code that sets lane-cell on by default sits in a branch that cannot run on gfx906: `src/core/arch_defaults.cpp:28` declares an empty table, `:29` enters only when `gfx_arch_is_gfx12` is true, `:63` returns that empty table for anything that is not gfx1151, and `include/strata/kernels/gfx_arch.hpp:36` defines gfx12 as gfx1200 or gfx1201 only. gfx906 appears zero times in that header. So `arch_defaults.cpp:51`, which does push `STRATA_ATTN_LANECELL=1`, is dead code here.

Consequences, stated plainly:

- Arm 01 leaves lane-cell unset, which is **off**. Arm 08 sets it to `0`, which is also **off**. Setting `0` changes nothing, so **08 versus 01 isolates query swizzle**.
- Arm 09 is arm 08 plus reduce12, so **09 versus 08 isolates reduce12**.
- Arm 10 sets lane-cell `1` and nothing else, so **10 versus 01 isolates lane-cell on its own**.
- Swizzle cannot run while lane-cell is on, because `qsa_decode_attn.cu:972` gates the swizzle path on `!lane_cell` and the batched slots path declines under the same condition at `:1097`–`:1100`. That is why arm 10 leaves the swizzle keys unset rather than setting them to `0`: off either way, and no dead key to misread.

| Contrast | What it isolates | Why it is valid |
|---|---|---|
| **08 versus 01** | Query swizzle | Lane-cell is off in both, because unset means off on gfx906. Only the swizzle keys differ. |
| **09 versus 08** | Reduce12 | Both have lane-cell off and swizzle on. Arm 09 adds reduce12 and its trace key. |
| **10 versus 01** | Lane-cell | Arm 10 sets lane-cell on; swizzle and reduce12 stay unset and cannot engage. |
| **08 or 09 versus 10** | **Nothing attributable** | This moves lane-cell **and** swizzle together. A difference may be a lane-cell effect, a swizzle effect, or both. |

**08 or 09 versus 10 is not a valid attribution.** Do not read a speed difference between a swizzle arm and the lane-cell arm as a swizzle win: lane-cell moves at the same time. Compare the swizzle arms against arm 01, which holds lane-cell off. Arm 10 answers the lane-cell question on its own, not the swizzle question. `admission.NEEDS` records four dependencies, `04` needs `02`, `05` needs `02`, `06` needs `03` and `09` needs `08`, and the runner enforces each on the submitted `--arm` order. Arms 08 and 10 are each a single change against arm 01 and need no other arm to have run first.

## Engagement witness for arms 08 and 09

Timing cannot prove that swizzle engaged. Setting the key only shows intent and eligibility, not that the kernel ran the swizzle path. The arm 08 and arm 09 qualification receipts must therefore carry a field `request1_per_query_witness` showing request 1 served through the per-query path while the batched slots path declined, in the swizzle-on, lane-cell-off mode (`09` also with reduce12 on). A missing, ambiguous, wrong-mode or late-only request-1 witness refuses the arm and withholds leg 2, with no retry and no borrowed marker. This follows the standing record in `brainfile.txt:3921` (request-1 witness required) and `brainfile.txt:3756` (the batched slots path declines when the swizzle key is set, so a swizzle leg is not comparable to a swizzle-off leg).

Arm 10 does **not** need an engagement witness: swizzle cannot engage while lane-cell is on (`qsa_decode_attn.cu:972`), so there is no swizzle engagement to witness. Its proof instead records lane-cell on with swizzle and reduce12 off. The package plan records this exemption and its reason.

Because a config file is only a claim, the runner also proves the switches on the running engine: it reads the engine's own `/proc/<pid>/environ` and requires `STRATA_ATTN_LANECELL` to equal that arm's exact value, every key the arm sets to carry its exact value, and every key the arm does not set to be absent or not starting with `1`. A live mismatch refuses with `REFUSE_REGIME_DRIFT` before any graded leg. The captured values are saved as `live_feature_env` in `arm-identity.json`.

## Original reviewer contract

Historical text. The latest operator instruction supersedes only the aggregate timing requirement below; the remaining acceptance gates still apply.

> Before stopping, verify the approved live production owner on 8009, preserve its history, and verify the trial lane is unused. The same designated owner ends supervisors through their state files, invokes `stop-prod.sh` once as a separate operation, and verifies 20 seconds of quiet. Then write and read back a fresh `preboot-quiet.json` before launching any arm. A busy port at that gate refuses trial boot and enters restore or recovery hold. Never accept a prior receipt or require an external stop.

> Reject static and live lane mismatches with `REFUSE_TRIAL_SOCKET_MISMATCH` and test each socket endpoint and HTTP path independently. Record checked live argv and listener ownership, and hash only log bytes proven fresh for that launch. Add a stateful offline lifecycle test that starts with occupied 8009 and becomes quiet only after the approved stop. Fix the 5 h budget and 45 min reserve; at dispatch require T=1.0 and at most one POST per named leg, with warmup graded first. Require all five legs for acceptance and retain the single verified restore completion.

## Binding re-review replacement text

> Before the sole approved stop, verify that the archive and tokenizer initialize and that the designated owner has an approved, executable disposition for each production socket path known to survive teardown. If not, refuse while production is serving. After 20 seconds of verified quiet, the same owner must record and apply that disposition to the identified, unbound residuals, verify both restore bind paths are absent, and retain ownership through health 200 and exactly one successful completion. Never silently delete an artifact or label an unchecked lock drained.

> Report live trial socket and HTTP mismatches under `REFUSE_TRIAL_SOCKET_MISMATCH` before a generic config-digest refusal can mask them. Hash only log bytes proven fresh by inode and offset, not by filename alone. Add independent tests and removal probes for the missing checks, including a stateful restore test that starts with the two known residual paths.

## Binding third verdict

> Before the sole stop, configure each recorder exactly as it will run, resolve and retain its shared-settings path, and smoke-check all five requests with that configuration. Require an operator-issued approval bound to the executing UID, host, output path, live production generation, and exact socket actions. It must expire and be consumed once under the window lock. Refuse before stop if any proof is missing.

> Route normal startup and recovery through the same cleanup gate: verify 20 seconds of quiet, write and read back a fresh receipt, then audit and unlink only the approved, pinned, unbound nodes. Hold exclusive control against socket-path changes from final verification through unlink; if that control cannot be established, hold recovery without unlinking. Map every failure to prove lock drain to `REFUSE_PRODUCTION_LOCK_UNVERIFIED`, except contention, which uses `REFUSE_PRODUCTION_LOCK_HELD`. Test approval replay, recovery without a valid receipt, and unprovable lock drain.


## Binding fourth-review replacement text

> Before stopping, verify an approval issued through a trusted operator-controlled channel; an executing-UID-owned JSON with the public grant reference is not proof of issuance. Establish and verify exclusive control of the source socket directory and quarantine against other writers before any rename. If that control or either node's identity cannot be proved, refuse before stop or hold recovery without moving or deleting either node. Test that an unidentified replacement remains at its original path and that a self-issued approval cannot start the stop.


The designated owner performs exactly **one** production teardown: standalone `stop-prod.sh`. That script terminates the production supervisor through its state file at lines 9–15. The runner does not separately signal that supervisor or invoke `stop-all.sh`. The state-file helper is trial teardown only. The 20-second quiet check depends on the `launch-prod-` process-prefix guard because the standalone script's sweep does not match the fastest launcher's name. It also checks the recorded supervisor and peer PID/start identities, not just process counts.

| When | Evidence or guard |
|---|---|
| Before stop, while production owns 8009 | Verify configurations, sidecars, launcher wiring and hashes, and executable restore authorization. Initialize the archive and CPU tokenizer and smoke-check all five frozen requests. `pre-stop.json` records the live owner/peer generation, source and rendered config pins, and trial socket/state/lock absence. `production-history-before.log` preserves the observed history bytes. |
| **After stop**, before any arm | `preboot-quiet.json` records observation time, port 8009/free, original supervisor state path/PID/start ticks/gone, and the four production artifacts' observed node type, residual status, and drain evidence. The two legacy sockets are checked separately under `legacy_socket_observations`. Write it in the fresh window directory, read it back, and refuse trial boot on any discrepancy. The stop and these checks are inside the owner's restore-on-failure boundary. |
| Before graded arms and before restore acceptance | `arm-identity.json` and `restore-identity.json` include engine, server, helper and supervisor argv; listener owner/address and observed row; peer PIDs/start ticks; config, engine, helper and launcher hashes; socket wiring; and fresh log offsets, lengths, inode/device, and hashes. Peer PID/start ticks and matching open file descriptors bind the boot logs. New log inodes must not exist in the pre-launch inventory, must have a single link and a birth time at or after launch; an existing engine log is read only from its pre-launch size on the same inode. Both receipts are read back, re-stat executable device/inode for all four processes and the server/supervisor script paths, and recheck the log inode and recorded bytes. The script stat identifies the checked on-disk path; it is not a claim about Python’s in-memory source. |

**Trial artifacts must be absent; production artifacts must be drained.** Pre-stop `REFUSE_STALE_TRIAL_ARTIFACT` names every present trial socket, state or lock path, including dangling symlinks. For an identified stale artifact, the operator must verify ownership and that the recorded process is gone, move it into the window's own evidence directory, and record what was moved, its original and destination paths, and why it was safe. **Never delete an unidentified file.** The package does not move or delete trial artifacts itself. The approved stop and pair supervisor retain their existing cleanup behavior. Do not manually stop production to satisfy a receipt.

The standalone stop unlinks the older `prod-swift15-f16kv-mixed.sock` pair only; it does not unlink `run/prod-iq3xxs-ud-mixed.sock` and `run/prod-iq3xxs-ud-mixed2.sock`, or remove `run/prod-swift15-f16kv-mixed-supervisor.json` or `run/mixed-supervisor.lock`. These four paths are recorded in `production_artifacts`, even when residual. The Linux Unix-socket table must show no binding for the production socket paths; the runner does not connect to them. The state must still identify the pre-stop supervisor and its original PID/start must be gone. For an existing lock, the runner opens it without following symlinks, verifies its inode, attempts the supervisor’s non-blocking exclusive lock and closes the descriptor. Contention refuses with `REFUSE_PRODUCTION_LOCK_HELD`; open, stat, non-contention flock, and other proof failures refuse with `REFUSE_PRODUCTION_LOCK_UNVERIFIED`. The receipt records acquisition/release or verified absence. A residual production file is not evidence of a live service, and drained does not mean absent.

### Required restore authorization

**2026-12-17 operator grant:** “Yes, authorize that removal” applies only to `run/prod-iq3xxs-ud-mixed.sock` and `run/prod-iq3xxs-ud-mixed2.sock`, only after the approved stop, only as proven-stale unbound nodes with their recorded processes gone, and only with the removal recorded in the restore receipt. This grant authorizes touching no other artifact and never deleting an unidentified file. It does not authorize running this package now.

For a separately approved window, the operator issues a regular, non-symlink JSON file transferred to the executing UID (mode `0600` recommended). There is no executable approval shipped with the package. `--execute` requires `--restore-disposition APPROVAL_JSON` and the matching `--window-id`. The file has exactly two top-level keys: `approval` (the object below) and `hmac_sha256` (64 lowercase hex digits).

**Trust anchor:** The operator generates a fresh random 32-byte key per window in their own shell. An independent administrator installs **only** the lowercase hex SHA-256 digest of the raw key in `/etc/strata/production-window-hmac.sha256`. The runner requires that fixed file and its parent directories to be root-owned, not group- or other-writable, and not symlinks. There is no path override. A caller cannot select both a new key and a matching MAC without also changing the administrator-controlled commitment. Do not use the on-host SSH key. No real commitment was installed or checked in this offline repair.

The operator computes HMAC-SHA256 over the ASCII domain `strata-production-window-approval-v1` followed by a NUL byte, then the ASCII JSON bytes of the `approval` object: sorted keys, compact separators, ASCII escapes, no non-finite numbers, exactly one final LF. The outer file contains the MAC, **not** the secret. Supply the raw key as 64 lowercase hex digits through `STRATA_WINDOW_APPROVAL_KEY_HEX` in the operator's shell at window time. Never put the key on disk, in shell history, or in command arguments. Keep it out of subprocesses; the runner removes the variable from its working environment on initialization and drops its reference after verification. This is not a memory wipe. Same-UID or privileged processes that can read the initial process environment or memory can learn the key, potentially before ledger consumption; the owner must exclude them out of band. A copied approval is not reusable after the window ID is consumed. The mechanism does not authenticate a human independently of control of the key and administrator channel.

Verify the commitment and MAC before trusting any approval field. Missing or invalid proof refuses before stop under `REFUSE_RESTORE_DISPOSITION_ISSUANCE`; a correct-fields self-issued JSON cannot start the stop. The inner `approval` fields are:

| Field | Required value |
|---|---|
| `owner_uid`, `host`, `window` | Executing UID as an integer, exact host, and absolute output directory. |
| `window_id` | Fresh operator-issued 32-character lowercase hexadecimal ID, also passed on the command line. |
| `expires_unix` | Future absolute Unix timestamp in integer seconds. An expired approval cannot start a stop; expiry does not cancel recovery for an already-started window. |
| `production` | Object containing integer `generation`, integer `supervisor_pid`, and string `supervisor_start_ticks` from the approved live supervisor. |
| `approval_reference` | `2026-12-17 operator: Yes, authorize that removal` |
| `exclusive_socket_control` | Optional operator note; never used as proof of control. |
| `paths` | Exactly the two absolute paths `/mnt/srcds/Strata/run/prod-iq3xxs-ud-mixed.sock` and `/mnt/srcds/Strata/run/prod-iq3xxs-ud-mixed2.sock`, each mapped to `unlink_if_pinned_socket_is_drained`. |

`REFUSE_RESTORE_DISPOSITION` names both paths if the required authorization is missing or invalid. Specific diagnostics are `REFUSE_RESTORE_DISPOSITION_WINDOW`, `REFUSE_RESTORE_DISPOSITION_EXPIRED`, `REFUSE_RESTORE_DISPOSITION_GENERATION`, and `REFUSE_RESTORE_DISPOSITION_REPLAY`. The runner matches both paths to the live helper, pins their filesystem inodes with open descriptors, and saves the authorization digest. Under the window lock it consumes the window ID by creating an exclusive, durable marker in `run/.combined-window-approvals/`. It rechecks the live owner, generation and expiry after consumption and before invoking `stop-prod.sh`. Retain these markers; copying the approval or removing the output directory does not reset consumption. A failure after consumption does not make the approval reusable.

### One cleanup gate for normal startup and recovery

Both paths call the same gate: verify 20 seconds of quiet, exclusively create and flush `preboot-quiet.json`, and read it back against the current observation and approval. On write/read-back failure, `REFUSE_PREBOOT_QUIET_RECEIPT` holds recovery: no rename, no unlink, and no restore launch. Recovery cannot bypass the gate with quiet alone or use a receipt from a prior run.

**Directory control:** Before stop and again at the cleanup gate, open the source and quarantine directories without following their final symlinks. Record their path, device, inode, UID, GID and mode in `pre-stop-socket-control.json` and `restore-socket-control.json`. Reject other-writable directories. For a group-writable directory, resolve the GID and check explicit group members and accounts with that primary GID; record the group name, GID and both member lists, and reject any member other than the executing user or any failed lookup. Reject extended access ACLs. Both directories must be owned by the executing UID. The quarantine must be `0700`, initially empty, and on the same device as the source directory and the socket nodes. The runner accounts for every quarantine entry during capture. `exclusive_socket_control` is informational only and never authorizes an exchange. An unprovable control check refuses before stop or holds with `RESTORE_SOCKET_CONTROL_UNVERIFIED` without moving either socket.

The operator's read-only host measurement found source `run/` at mode `0775`, UID 1000, group `srcds`; only the executing user `srcds` is a member, and no other account has that primary GID. The operator also measured the ext4-family filesystem (reported as ext2/ext3), device 66305 for the project root and `run/`, and verified that `libc.so.6` exports `renameat2`. The runner independently requires same-device directories at preflight and probes exchange support on its own files in the quarantine before stop. Permissions and group checks exclude ordinary other-UID writers, not a process with the executing UID or root. The owner must exclude those writers out of band; an advisory window lock cannot enforce it.

**Identity and exchange:** After receipt acceptance, open both original names relative to the source directory descriptor using `O_PATH | O_NOFOLLOW` and `fstat`. Compare the full observed identity (including device and inode) against the pre-stop pin and accepted receipt before exchanging either node, then recheck each original immediately before its exchange. A mismatch already visible at the original name is recorded and held under `RESTORE_SOCKET_PATH_BLOCKED` without moving it.

Each swap uses `ctypes.CDLL('libc.so.6', use_errno=True).renameat2` with argument types `(c_int, c_char_p, c_int, c_char_p, c_uint)` and return type `c_int`. The arguments are the source directory FD and encoded basename, quarantine directory FD and encoded basename, and `RENAME_EXCHANGE=2`. Linux x86-64 syscall number `316` documents the platform ABI; the code calls libc, not a hard-coded raw syscall. Each exchange uses a fresh `O_CREAT | O_EXCL` sentinel. Check both sides of the swap before treating the node as captured. If a replacement arrives after the final check and is exchanged in, exchange it back before any unlink, verify the returned identity, reverse earlier exchanges, record both operations and hold. The race test proves the replacement returns to its original path with the same inode and contents, quarantine contains only sentinels, and nothing is unlinked. This is reversible capture, not a conditional rename: a racing replacement can be briefly moved. It is not protection against a second same-UID or root mutation, process interruption between swaps, or failed reversal. An unverifiable reversal holds without unlink and requires owner review; it does not overwrite a path that no longer contains the expected sentinel.

After both captures are verified, park only the runner's sentinels in quarantine with `RENAME_NOREPLACE=1`. Recheck both original paths absent and the quarantined inode identities before the sole socket unlink route, which acts only inside quarantine. The audit records identity, exchanges, any reversal, and removal; the restore completion receipt includes the actions. `EINVAL`, `ENOSYS`, or any other `renameat2` error is `RESTORE_SOCKET_CONTROL_UNVERIFIED`: refuse before stop if the probe fails, or hold recovery without unlinking, reversing earlier successful exchanges where possible. There is no plain-rename fallback. Restore still requires loaded HTTP 200 and exactly one successful completion.


**Bounded operations, no aggregate cutoff:** Trial readiness gets up to 900 seconds per arm; each benchmark POST has a 1,800-second wall-clock timeout and zero retries. Each restore readiness check gets 10 seconds and the one restore completion gets 120 seconds. Stop and trial teardown bounds are unchanged. Approval must still be current when invoking the stop; its expiry does not cancel an in-progress restore. Failure or STOP/cancellation still leads to the existing restore flow, or a recovery hold if restore cannot be proved.

## Stop-independent initialization

Do not defer a check or initialization that can fail while production is still serving. Before the stop, the runner imports the archived recorder and its Phase 0 dependency, loads and constructs the AB9 sampler without starting it, sets each recorder’s `OUT`, `DRAFTING`, and `ENGINE`, resolves and retains its shared-settings path, loads the pinned CPU frontend and pack tokenizer, and exercises all named request builders against the message/body pins and the 154,734-token count without HTTP. The count is cached only for those exact canonical bytes. The configured recorder and count are reused after boot; those settings and path resolution are not repeated. The adapter then binds the observed server log, live identity and health/transport callbacks, and records startup evidence. Filesystem birth-time support for fresh log proof is also checked before the stop.

Actual engine startup, attached generation, live argv/listener/log evidence, device memory polling, engine-bound RSS reset, generation, and EOS grading require the new processes or real requests. They cannot be proved with no boot, model or GPU. Those are not part of the CPU smoke check and remain runtime gates.

## Every outgoing speed leg is pinned

Historical pins from all five baseline leg records, `../speed_five_warm_legs_d995df88_e4863709_fresh_20261217/fastest_looped_speed/records/leg_warm*.json:71–73`:

- Sorted-key messages JSON SHA-256: `1f07079669e01da3b66e160d5bcceeadfda78073639e17a64033728109a47581`.
- Sorted-key speed-body JSON SHA-256: `ec98ceef55f7d9f0fc048e2a713dd81df27174acdc362a2b893498e0029806eb`.

For each send, `prompt_identity.py` serializes the outgoing body once into immutable UTF-8 sorted-key JSON bytes using the historical canonicalization. It extracts `messages` from that byte snapshot, hashes its sorted-key JSON, hashes the full byte buffer for speed legs only, and looks up the independent 154,734-token result established before stop by rendering and encoding those exact canonical bytes with the pack tokenizer at `/mnt/srcds/ai/iq3xxs-ud/tokenizer`. It then rechecks messages from the same snapshot immediately before passing those exact bytes to `Request.data`. The transport does not reserialize a bytes body. The token count is an independent check, not a substitute for identity. Temperature-zero requests are not checked against the speed-body pin. The restore completion is a separate availability check and is outside the benchmark contract.

`31d3375f468725b2cabdbc38118b68e9d2a6630d75ad73dbb8c2e0fd518f1a83` was computed from a newly reconstructed wire body on 2026-12-17. It is not a recovered wire digest and is not pinned. No archived wire body or full request fixture was found in the supplied reconstruction scope.

The combined driver owns the five named legs, grades warmup before leg 2, checks T=1.0 immediately before dispatch, rejects a second attempt for any name, and accepts only the complete ordered set. It calls the archived recorder one leg at a time and reuses its EOS proof, grading and AB9 memory sampler. There are no redirects, client retries or speed threshold. The arm server receives `STRATA_START_RETRIES=0`. No archive boot/stop/restore entrypoint is called.

## Mock validation and refusal map

Results for this ten-arm package: `python3 -B -u test_window_runner.py` (158 tests, exit 0); `python3 -B -u run_removal_probes.py` (111/111 guard removals made the corresponding clean test fail, exit 0); `bash -n trial-launcher.sh` (exit 0, parse only); `bash -n run_read_only_ten_arm_plan.sh` (exit 0); read-only ten-arm PLAN with no `--execute` (exit 0). Exact raw numbers and digests are in `VALIDATION_REPORT.txt` and `verification_logs/`. Superseded baselines for comparison: the seven-arm integrated package recorded 140 tests and 107/107 probes; the round-five baseline before the schedule-only change recorded 103 tests and 89/89. The mutation runner replaces the stated guard in memory. No live endpoint, socket bind, production process inspection, or real signal is used by the tests. Read-only collection: `python3 -B -u test_window_runner.py --collect-only` lists every test ID (exit 0) without constructing fixtures or running tests. Full tests and probes need a writable project `run/` directory, not a writable package; the recorded results are the author's, not an independent reviewer run. The schedule fixtures exercise ordered dispatch beyond both superseded schedules, finite operation bounds, legacy option rejection, and STOP-to-restore. Full-suite revalidation for this ten-arm package is recorded in `VALIDATION_REPORT.txt`.

| Refusal | Test name (omit `test_`) |
|---|---|
| `REFUSE_TRIAL_SOCKET_MISMATCH` | `historical_launcher_refused`, `socket_gate_precedes_stop`, `changed_launcher_wiring_refused`, `changed_config_socket_refused`, `changed_argv_socket_refused`, `wrong_port_refused`, all `live_*_socket_1` and `_2`, `live_server_port`, `live_config_address`, `live_listener_owner`, `live_config_port_wins_over_digest`, `live_health_path_wins_over_digest` |
| `REFUSE_BENCHMARK_INIT`, `REFUSE_PRESTOP_PEER_CHANGED` | `benchmark_initialization_failure_precedes_stop`, `prestop_peer_change_refuses` |
| `REFUSE_RESTORE_DISPOSITION_EXPIRED`, `REFUSE_RESTORE_DISPOSITION_WINDOW`, `REFUSE_RESTORE_DISPOSITION_GENERATION`, `REFUSE_RESTORE_DISPOSITION_REPLAY` | `expired_approval_refuses`, `other_window_approval_refuses`, `stale_generation_approval_refuses`, `approval_replay_refuses_before_second_stop` |
| `REFUSE_RESTORE_DISPOSITION` | `restore_authorization_required_before_stop`, `restore_authorization_names_exact_paths` |
| `REFUSE_PRODUCTION_LOCK_UNVERIFIED` | `lock_open_error_unverified`, `lock_stat_error_unverified`, `lock_flock_error_unverified` |
| `REFUSE_RESTORE_DISPOSITION_ISSUANCE` | `self_issued_approval_cannot_stop`, `caller_selected_key_cannot_stop`, `missing_operator_key_cannot_stop` |
| `RESTORE_SOCKET_CONTROL_UNVERIFIED` | `group_primary_member_refuses_without_capture`, `unreadable_group_refuses_without_capture`, `other_writable_directory_refuses_without_capture`, `occupied_quarantine_refuses_without_capture`, `capture_race_returns_unidentified_inode_to_original_path`, `exchange_einval_holds_without_unlink`, `exchange_enosys_holds_without_unlink` |
| `REFUSE_PRODUCTION_LOCK_HELD`, `RESTORE_SOCKET_PATH_BLOCKED` | `restore_refuses_held_production_lock`, `restore_refuses_replaced_residual` |
| `REFUSE_PREBOOT_PORT_BUSY` | `busy_port_after_stop_restores` |
| `REFUSE_PREBOOT_SUPERVISOR_LIVE` | `recorded_supervisor_live_refuses`, `residual_state_live_owner_refuses` |
| `REFUSE_STALE_TRIAL_ARTIFACT` | `dangling_socket_refuses_before_stop`, `leftover_state_and_lock_refuse_before_stop` |
| `REFUSE_PRODUCTION_SOCKET_LIVE`, `REFUSE_PRODUCTION_STATE_CHANGED`, `REFUSE_PREBOOT_PEER_LIVE` | `production_residuals_and_live_bindings`, `residual_state_changed_owner_refuses`, `recorded_peer_live_refuses` |
| `REFUSE_PREBOOT_STACK_LIVE` | `orphan_stack_restores`, `surviving_fastest_launcher_breaks_quiet` |
| `REFUSE_PREBOOT_QUIET_INSPECTION` | `unverified_inspection_restores` |
| `REFUSE_PREBOOT_QUIET_RECEIPT` | `mismatched_quiet_receipt_restores`, `recovery_without_accepted_receipt_preserves_nodes`, `recovery_receipt_write_failure_preserves_nodes` |
| `REFUSE_ARM_IDENTITY`, `REFUSE_RESTORE_IDENTITY` | `wrong_live_engine_digest_refuses_before_any_leg`, `wrong_restore_binary_refuses_identity` |
| `REFUSE_ARM_IDENTITY_RECEIPT`, `REFUSE_RESTORE_IDENTITY_RECEIPT` | `missing_arm_receipt_refuses_before_leg`, `wrong_restore_receipt_refuses` |
| `REFUSE_PROMPT_MESSAGES_DIGEST` | `first_leg_messages_refused` (0 sends), `second_leg_messages_refused` (1 send); both fail if the comparison is removed |
| `REFUSE_SPEED_BODY_DIGEST` | `speed_body_digest_refused` |
| `REFUSE_RENDERED_TOKEN_COUNT` | `wrong_rendered_count_refused_separately` |
| `UNPROVEN_ARM_BOOT_BINDING` | `unproven_arms_refused_before_socket_or_health` |
| `REFUSE_QUALIFICATION_MISSING`, `REFUSE_QUALIFICATION_STALE`, `REFUSE_QUALIFICATION_UNSIGNED`, `REFUSE_QUALIFICATION_HASH_MISMATCH` | `held_arms_refuse_without_receipt`, `stale_receipt_refuses`, `forged_receipt_refuses`, `hash_mismatched_receipt_refuses`, `arm_10_refuses_missing_stale_unsigned_and_hash_mismatched_receipts` |
| `REFUSE_ENGAGEMENT_WITNESS` | `swizzle_arms_refuse_without_a_request_1_engagement_witness` (absent and late-only), `swizzle_arms_refuse_an_ambiguous_or_wrong_mode_witness`, `arm_09_witness_must_show_reduce12_engaged` |
| `REFUSE_QUALIFICATION_UNSIGNED` (arm 10 proof) | `arm_10_refuses_a_receipt_that_does_not_show_lane_cell_on` (lane-cell `0`, empty, `null`, absent), `arm_10_refuses_a_receipt_that_shows_swizzle_or_reduce12_on` |
| `REFUSE_REGIME_DRIFT` (live engine environment) | `live_feature_proof_requires_lane_cell_on_and_swizzle_off` (lane-cell absent/`0`/`` and any swizzle or reduce12 key enabled), `live_feature_proof_holds_the_swizzle_arms_to_their_own_switches` |
| (no refusal expected) arm 10 | `arm_10_needs_no_swizzle_engagement_witness` |
| (no refusal expected) 01/02/04/05 | `proven_arm_admission_is_unchanged_by_the_extension`, `proven_arms_admit_without_qualification_receipt` |

The stateful lifecycle starts with occupied 8009 and does not become quiet until the mocked single stop. A separate stateful test enters the real `Host.restore` with both synthetic residual socket paths present. It exercises the actual drain check, lock probe, authorized cleanup, receipt read-back, history check and single-completion control flow. Quiet timing, process ownership observations, launcher, live identity capture and HTTP responses are mocked because an offline test cannot boot or contact production. Tests write synthetic fixtures only under project `run/`; they do not read neighboring arm configs. Other tests cover the pre-existing health/ownership, missing config/state, single stop, plan, teardown and recovery contracts; `run_removal_probes.py` enumerates the guards it deletes.

## What remains unproved offline

No end-to-end live lifecycle witness: this session did not launch the trial or restore stack, sample real serving traffic or GPUs, validate the receipts against a live generation, or run the real pack count. The count comes from the supplied read-only reconstruction; the new code was tested with a mocked tokenizer seam. The live production state was not inspected. No window-time approval file was issued, inferred, or consumed.

## Evidence provenance (reviewer C2)

The 158 unit tests and the 111 guard-removal probes were run by the author lane. The parent confirmed them through digests. They were not independently re-run by the reviewer. A green offline suite is not live qualification.

## Receipt hash limit (reviewer C3)

Qualification-receipt proof hashes are shape-checked and binding-checked only, not semantically verified offline. The arm 06 complete per-dispatch witness and the arm 07 serving evidence must be reviewed independently by a human before any receipt is signed.

## Archived grader (reviewer C4)

`window_runner.py:80` names the archived grader:

- Path: `run/pp-opt-warm-temp0-20261214/window3/fastest_atom_pin_evidence_draft_20261217/run_warm_temp0_ladder.boundary_candidate.py`
- sha256: `e486370919d5d510c7cbc1d619852bdb6c57a78d6c64dd0b577df3feeaa5e15c`

The on-disk digest matches the pinned `ARCHIVE_SHA` (`window_runner.py:83`). The digest IS verified in code: `window_runner.py:1099–1100` runs `need(digest(ARCHIVE) == ARCHIVE_SHA and digest(PHASE0) == PHASE0_SHA and digest(SAMPLER) == SAMPLER_SHA and digest(CHECKLIST) == CHECKLIST_SHA, 'archived evidence/runner/sampler drift')` inside `Host.preflight` (def at `window_runner.py:1081`). It is also behaviour-checked in `prepare_archive` (`window_runner.py:569–574`), which imports the module and requires at `window_runner.py:573–574` that `archived.LEG_NAMES == LEG_NAMES`, `archived.FASTEST_ARM == ARCHIVED_ARGS[5]`, and `not archived.BOUNDARY_CAPTURE and not archived.STEP2_SEQUENCE`. So the grader is digest-verified and behaviour-checked; there is no unverified residual for the grader itself.

## Key commitment shared by two roles

The restore-approval role and the held-arm qualification role share one root-owned commitment file. `window_runner.py:89` sets `APPROVAL_KEY_COMMITMENT` and `window_runner.py:90` names `STRATA_WINDOW_APPROVAL_KEY_HEX`; `admission.py:197` sets `QUALIFICATION_KEY_COMMITMENT` and `admission.py:198` names `STRATA_QUALIFICATION_KEY_HEX`. Both constants point to `/etc/strata/production-window-hmac.sha256`. The file holds one 64-hex SHA-256 digest (`[0-9a-f]{64}` with an optional final newline). `window_runner.operator_key_commitment()` (`window_runner.py:661–677`) requires the file and parent directories to be root-owned, not group- or other-writable and not symlinks, and `verify_approval_issuance` compares SHA-256 of the restore key to that digest (`window_runner.py:685–687`). `admission.key_commitment()` (`admission.py:456–466`) requires a root-owned regular file not group- or other-writable and `signature_ok` compares SHA-256 of the qualification key to the same digest (`admission.py:480`). Both supplied keys must therefore hash to the single digest; the same commitment covers both roles. The runner pops the environment variables from `os.environ` (`window_runner.py:463`, `:941`). Measured on this host, `/etc/strata/production-window-hmac.sha256` is absent (`ls` reports No such file or directory), so restore-approval verification refuses with `REFUSE_RESTORE_DISPOSITION_ISSUANCE` and qualification admission refuses with `REFUSE_QUALIFICATION_UNSIGNED` until an administrator installs the file.

## Qualification receipt

A held arm is admitted by `window_runner.admit_bound_arms()` (`window_runner.py:453–475`), which pops `STRATA_QUALIFICATION_KEY_HEX` from the environment (`window_runner.py:463`) and calls `admission.admit()` (`admission.py:555–568`) with the key commitment path. `admission.admit()` first checks `--arm-authorization` (`admission.py:557`), then requires the receipt file `<out>/qualification/<arm>.identity.json` where `<arm>` is the full arm name such as `03_down_projection_default_control` (`admission.py:558–559`). The path must be a regular file and not a symlink (`admission.py:559`). The file must parse as JSON with exactly two top-level keys, `receipt` and `hmac_sha256` (`admission.py:474–476`). The `hmac_sha256` is HMAC-SHA256 with the key supplied as 64 lowercase hex digits in `STRATA_QUALIFICATION_KEY_HEX` over the ASCII domain `strata-qualification-receipt-v1` plus a NUL byte followed by the canonical JSON of the `receipt` object (`admission.py:196`, `:240–242`, `:477–486`). The key's SHA-256 must equal the digest in `/etc/strata/production-window-hmac.sha256` (`admission.py:456–466`, `:480`). After signature verification, `check_receipt()` (`admission.py:490–536`) checks the receipt fields: `live_evidence` true and no `fixture` or `release` claim, named arm and qualification role, bindings and artifact hashes, window path, authorized pins, qualification interval and generation 1, processes and logs, proof and drain evidence, and for arms 08/09 the request-1 engagement witness. A passing receipt admits the arm with status `ADMITTED_WITH_QUALIFICATION` (`admission.py:567–568`). No receipt-minting script or documented procedure ships in this package; minting a signed receipt is an operator step.
