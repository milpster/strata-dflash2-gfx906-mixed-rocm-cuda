# Review: the main merge cdea737e41 (16 resolutions, flagged items, completeness)

Audit of \`/mnt/srcds/Strata-wt-merge\` main = **cdea737e41** (parents c36f4109fd bench tip, c6c5c01353 engine tip;
base 919c4214; fork/main b7d46f9 ancestor, 0 behind / 378 ahead). Records and source only: no GPU work, no
\`:8009\` traffic, no boots. Helper: \`bench/fault-va/out/review-tg-ab/merge_audit.py\`.
Tags: [M] measured, [D] derived, [S] source/config, [U] unknown.

## 0. Verdicts

| # | check | verdict |
|---|---|---|
| 1 | 16 resolutions | **PASS [M]/[S].** All 16 verified in the merged tree. 4 are true unions (0 lines lost on either side: pin_budget, expert_source, conversation_copy, generate.cpp), CMake is a union but for one superseded comment, and 11 take one side deliberately - the CUDA helper's reserve pair, README, and the 8 UD-repoint files. In every single-side case I checked that what was dropped is exactly what the declared feature supersedes (or, for README, text that was wrong). **One semantic consequence the message understates:** the only main-side caller of the reserve helper (the CUDA helper) now takes the branch's floor **0** and the branch's budget rule - intended (that is the promoted tuple) but it is a behaviour change to fork/main's helper, not a no-op |
| 2 | flagged: lambda fixes | **PASS [M].** Real defect in fork/main (\`clang++\` hard-errors on a static capture: \`'reserve' cannot be captured because it does not have automatic storage duration\`; GCC only warns) and the \`[]\` fix is behaviour-identical: both lambdas read function-local **statics** by name, which need no capture, and both are used in scope |
| 3 | flagged: ROCm 7.1 shadowing | **PASS on the record, one gap [S].** Already durable in three places (README:232, journal/pool-admission-fix-2026-11-21.md:129-130, .opencode/skill/strata-tuning/SKILL.md:31) and in this merge message. **But README:225's command \`sh tools-port/configure-906.sh build-906\` names a script that is not in the tree** (untracked; it exists only at \`/mnt/srcds/Strata-wt-0218/tools-port/configure-906.sh\`) |
| 4 | completeness | **PASS [D].** Every main-side line the merge dropped is the floor-64 set it was meant to supersede (8 hpp + 58 test + 7 helper_main) plus one CMake comment; the one branch line dropped (README \`-15\` -> \`-ud\`) was **wrong** and dropping it was right (artifact below). Resolutions touched only the 16 conflicted files; the cold-fill markers are present |
| 5 | commit message | **PASS with two rationale errors [S].** All 16 files are named with a rationale (the three configs as a brace-glob, p2_measure as \`x2\`). Wrong: "Nothing main had is dropped" (floor-64 doc/const is), "main has since done its own UD repoint" for README (it did not, and should not), and "585 lines" (measured 571 added / 7 replaced) |

**Push-ready: yes.** The two demands are documentary and can land after the push: commit
\`tools-port/configure-906.sh\` (or inline its cmake line in README), and fix the two rationale sentences in a
follow-up note - the merge commit itself does not need rewriting for either.

## 1. The 16 resolutions, file by file

Evidence column = what I checked in \`cdea737e41\`; "lost" = lines one side added since 919c4214 that are absent
from the merged file.

| file | resolution | independent check |
|---|---|---|
| expert_helper_reserve.hpp (add/add) | branch's file | branch = main's symbols **plus** \`fill_budget_bytes\` + detail helpers; kept \`clamp_reserve_mib\`, \`kReserveCeilMiB=4096\`, \`kReserveWarnBelowMiB=256\`. Lost from main: **8** lines, all the floor-**64** doc/constant and its "the floor is 64" prose. Floor 0 is cited by main's own record: \`journal/helper-fill-budget-2026-11-21.md:87\` ("\`kReserveFloorMiB\` is now 0"), not by \`pool-admission-fix\` as the message says (that one *names* the silent 64 raise as the defect, :461-462). Cite both [S] |
| expert_helper_reserve_test.cpp (add/add) | branch's file | merged asserts floor 0, ceil 4096, warn 256, and keeps main's clamp cases (4097/99999/8796093022207 -> 4096). All **58** lost main lines are floor-64 assertions and their comments |
| helper_main.cpp | branch's budget rule + floor-0 wording, main's rest | main added 571 lines, **7** lost - all of them the "clamped 64..4096 / 64 remains testable" help text and its \`reserve_mib\` comment. Doc and code agree: merged help says \`clamped to 0..4096\` (:1818), budget call \`fill_budget_bytes(free_b, reserve_mib, 0)\` (:694), clamp at :2176 |
| pin_budget.hpp | both mlock lanes | main's 83 lines (STRATA_ARENA_MLOCK) and the branch's 211 (STRATA_NATIVE_MLOCK) are **both fully present, 0 lost each**: arena block 127-205, native block 206+. The branch's file had **no** arena lane (grep: 0 hits), so this is an append, not a splice of overlapping text - no dedup question. Interaction: native refuses any non-arena scope in \`arena\` mode (:327-330), so it cannot lock the pack twice; the two lanes lock disjoint pointers (native: data pack/GGUF shards expert_source.cpp:1600,1804, arena VA :6200; arena: cudaHostRegister spans pinned.cu:737, expert_source.cpp:4148,4192,7300,7349,7420); a same-VA double mlock is idempotent and each lane keeps its own counters, so no double accounting beyond one VmLck entry. \`ram_pool.cpp:272/189\` locks/unlocks only its own anonymous map. **Both knobs are absent from every prod/champion config** -> inert in prod [S] |
| expert_source.cpp | main's gate refactor + branch's transient rejection | main's 409 added lines: **0 lost**; branch's 135: **0 lost**. \`gates_pass_locked\` is main's and is called before any bytes move (:7925, :7946, :7979, :7989); the branch's rejection lives only in \`generate.cpp\` and only **drops** swaps (see section 3). FileExpertSource keeps main's \`[reserve]\` -> \`[]\` fix (:2642) |
| conversation_copy.hpp | both guards | both includes (main's \`vram_guard.hpp\`, branch's \`ptr_guard.hpp\`) and both checks in \`copy_nonblocking\` (new \`site\`/\`buf\` args feed the ptr guard) [M] |
| generate.cpp | include + body union | main's 149 added: **0 lost**; branch's 1084: all present (COLD_FILL arms 1/2/3, pool leases, transient drop, ptr guards, STATE_HASH). Includes: main's \`tail_skip\` lane intact, branch's \`ptr_guard\` present [M] |
| CMakeLists.txt | union | main's \`read_once_test\` and \`tail_skip_guard_test\` \`add_executable\`+\`add_test\` both present; branch's 163 added lines: **0 lost**. Lost from main: **1** comment line, replaced by the branch's floor-0 wording at :1219-1222 |
| README.md | main's side | main's 171: 0 lost; branch's 1: lost. The branch had relabelled the teacher-forced yardstick row \`iq3xxs-15\` -> \`iq3xxs-ud\`. The measurement artifact says -15: \`bench/ab-v0210/quality/out/yard-v0211-B.tsv.stderr.txt\` names \`iq3xxs-15\`. **Dropping it was correct**; merged README:84/157 keep -15 consistently |
| ab9_pcie_ctx.sh, launch-prod-swift15-...-mixed.sh, p2_measure.hpp/main | main's side | main's 49/13/4/6 added lines all kept. Branch's changes there were the UD repoint (main already carries \`run_acceptance.py:71\` + UD at p2_measure.hpp:416, p2_measure_main.cpp:9,11,22) and, in the branch's own words, the per-arm \`$hbin\`. Functional loss: **none**; 3 branch comment lines in p2_measure_main.cpp are superseded by main's equivalent wording |
| prod-config-swift15-{dflash-w4-q4_0-mixed, dflash-w4-q4_0, f16kv-dflash-w4-q4_0-mixed}.json | main's side | all three merged configs: 5 \`iq3xxs-ud\` refs, **0** \`iq3xxs-15\`; \`exe\` = main's v0210/v0210/v0219. Main's 108/98/119 added lines all kept |

## 2. The lambda captures: real defect, genuinely identical fix

| site | fork/main | merged | compiler evidence |
|---|---|---|---|
| expert_source.cpp \`begin_read_once\` | \`[reserve](uint64_t need)\` (:2607) | \`[](uint64_t need) { ... available >= need + reserve; }\` (:2642) | \`clang++ -fsyntax-only\`: **error**, "cannot be captured because it does not have automatic storage duration"; g++: warning only |
| prefill.cpp helper claim-batch | \`static const bool hp_batch_noted = [hp_batch]{...}\` | \`[] { ... hp_batch ... }\` (:5467) | same class |

Both \`reserve\` and \`hp_batch\` are \`static const\` **function-locals**, and a lambda refers to a static by name with
no capture; \`[]\` is legal there and semantically identical, including for \`read_once_room_\`, which is stored in a
member and called later (a static needs no capture at any call site). So: the defect was real in fork/main (it is
ill-formed C++ that GCC let through), the box never compiled it (build-906 is Oct 5, the commits are Nov 13), and
the fix changes nothing at runtime [M].

## 3. gates_pass_locked vs the branch's transient rejection: no bypass either way

- \`gates_pass_locked\` (main, \`expert_source.cpp:7989\`) is the admission+budget check, and it runs before any
  bytes: "admit + budget: no bytes read before they pass" (:7925), and again under the lock after staging (:7946,
  :7979).
- \`transient()\` is a source property, not a gate: base default false (expert_source.hpp:277), overridden by
  FileExpertSource (:1080) and PoolExpertSourceAdapter (:1488). \`ForesightSwap\` is not an \`ExpertSource\`.
- The branch's addition sits **after** the swap list exists and only removes entries whose count-limited source
  cannot provide the bytes now ("their slots keep their experts", both the serve and the generate arm). A refusal
  therefore cannot admit anything: it converts a copy into no copy. Conversely, a main-side gate refusal removes
  the swap before the branch's loop ever sees it.
- One honest asymmetry [S]: the drop does not decrement the miss \`gates_pass_locked\` booked (\`count_miss\` true),
  so hit/miss counters over-report misses by the number of dropped swaps. Statistics, not correctness; worth a
  line in the next statistics reading, not a change here.

## 4. What main (fork/main) could have lost outside the conflicts: nothing

- \`git diff --stat b439a6252f cdea737e41\` = **exactly the 16 conflicted files** (48 insertions, 542 deletions).
  b439a6252f is the tree git would produce with no human resolution, i.e. every non-conflicted file was unioned
  mechanically and no resolution reached outside the conflicts [D].
- The only lines of main's since-base work missing from the merged tree are the floor-64 set (8 + 58 + 7 lines)
  and one CMake comment - all four superseded by the declared floor-0 feature, all of them verified above [M].
- No conflict markers in the merged tree (\`git grep '<<<<<<<'\` hits only journal prose). Working tree clean;
  \`main\` is 378 ahead of fork/main and **not pushed** [M].

## 5. The ROCm 7.1 shadowing: recorded in prose, but the named script is missing

The mechanism is recorded, and correctly: README:232 says \`configure-906.sh\` adds
\`--gcc-install-dir=.../gcc/x86_64-linux-gnu/15\` and \`-isystem /opt/rocm-6.1.0/include\` because the distro
\`/usr/include/hip\` wants \`__builtin_amdgcn_wavefrontsize\`; \`journal/pool-admission-fix-2026-11-21.md:129-130\`
records the same two traps plus the \`ldd\` soname check; the local tuning skill repeats it; this merge message
adds the \`-I\` -> \`-idirafter\` dedup detail. So the knowledge does not die with the session [S].

**The gap:** README:225's build command is \`sh tools-port/configure-906.sh build-906\`, and \`tools-port\` is not in
the tree at all (\`git ls-files\`: no match; no such path in the merge worktree). The script survives untracked at
\`/mnt/srcds/Strata-wt-0218/tools-port/configure-906.sh\`. Demand: commit it (and \`configure-cuda-helper.sh\` if it is
the same shape), or replace README:225 with the literal \`cmake -S . -B build-906\` line carrying both flags. A
builder following main's README today gets "No such file or directory" - the one failure mode this item exists to
prevent.

## 6. Message corrections owed (post-push, no rewrite needed)

1. \`expert_helper_reserve.hpp\`: "Nothing main had is dropped" -> main's floor-64 constant, its doc paragraph and
   its three test assertions are dropped, **by design**; the citation for \`kReserveFloorMiB = 0\` is
   \`journal/helper-fill-budget-2026-11-21.md:87\`.
2. \`helper_main.cpp\`: "fork/main's 585 lines of other evolution kept" -> measured 571 added, **7 replaced**, 564
   kept.
3. README bullet: "main has since done its own UD repoint" is false and would be a wrong edit - main keeps
   \`iq3xxs-15\` because the yardstick ran on it (\`yard-v0211-B.tsv.stderr.txt\`). The branch's \`-ud\` relabel was
   the error; say so, so the next doc pass does not "restore" it.
4. Note that the helper source in main is now ahead of the **promoted** helper binary \`9d16742d\`: the merged
   helper adds nothing the promotion did not have functionally (the budget rule and floor 0 are the 2026-11-21
   fixes the champion already runs), but a future rebuild will not reproduce 9d16742d byte-for-byte [U - no
   commit->digest map for 9d16742d exists in the records].

## 7. Bottom line

The merge is **sound and push-ready**. Four resolutions are true unions with zero loss on either side, CMake loses
only one superseded comment, and the eleven single-side ones drop exactly what the declared feature supersedes (or,
for README, text the artifacts contradict); the two compile fixes
are real defects with identical replacements; no fork/main work outside the 16 files was touched; and the message
names all 16 files, with two rationale sentences that need correcting and one command (\`tools-port/configure-906.sh\`)
that needs to be committed before the next builder follows the README.
