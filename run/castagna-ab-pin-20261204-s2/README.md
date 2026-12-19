# S2 pin - STRATA_DBG_FEAT per-stage routing dump (ids-dump window W2)

Frozen copies of the binaries the ids-dump window boots, plus the identity a window verifies BEFORE it
fires a leg. Trial artifact: never promoted, never replaces a prod pin - promotion is the operator's
word alone. Made by the fixer lane for W2 of the operator-approved ids-dump window. The old pin
(run/castagna-ab-pin-20261203-fix1) is untouched.

- engine: strata-engine = /mnt/srcds/Strata-wt-helper-ipc/build-906/strata, sha256
  c10130e5254db89c913069dee6e9d7ca7ce88d87a00034153d824855003729e8, sha16 c10130e5254db89c, 50309840 B
  (this pin was UPDATED IN PLACE on 2026-12-04 after the oracle's F2 repair. Its FIRST BOOT was
  2026-12-04 21:09:43 - RACEIDS1W-engine.log:6, "engine started" naming this rpcw-hip/strata, and
  rehearsal-raceids1w-20261204.log:5 verified the sha (sha256=c10130e5... MATCHES) with :52's
  identity line. That is 24 min 12 s before this README was first written (21:33:55; commit
  c305a8c6a7 at 21:34:22); the mtime is later now because this line was corrected 2026-12-05. The
  binary's mtime (16:06:38) predates that boot and its sha still matches, so the booted bytes are
  these bytes. An earlier version of this line said "it had never been booted"; that was FALSE.
  NOTE logs/RACEIDS1W-identity.txt is overwritten per boot and holds the SECOND boot's identity
  (2026-12-04T22:26:39) - cite the rehearsal log for the first.)
  Two earlier engines it held are SUPERSEDED and no window may use them:
    0f205a64f1bb296f93b500d2641d51055db50a4e3d24bf192cd541925b752f3c  (W1 only, before F2)
    ddc1dc36adc3f751159b2a689c27d6e55c9ee0449b0b45ad8603d1b457f7b2d5  (F2 before the once-per-stage
    open fix, which retried the fopen and the log line on every MoE layer))
- helper: strata-expert-helper-patient = COPIED from run/castagna-ab-pin-20261203-fix1 (the pair rule:
  the runner dies without the executable helper; the helper binary is REUSED, not rebuilt - this change
  is engine-side only), sha256
  2204741d231232d64752998894d6f33d998032195501212dbc608e20dd3168d1, sha16 2204741d231232d6, 53399600 B
- source: helper-ipc-diet @ 2bc3112b166e7e0b5dbdad2c583932d82ee441b5 ("[Engine] STRATA_DBG_FEAT: say so
  when the routing dump cannot be opened"), parent 59899f76683e0faa61d4260b88c1558ff2b8c3eb ("[Engine]
  STRATA_DBG_FEAT: one routing dump per stage, flushed at chunk exit"), grandparent
  05c7817339e6d94c289287b010a84e3e091060aa.  The touched regions were byte-identical to the recon pin
  321023f602 before the first edit.
- build options: STRATA_HIP_GFX906=ON CMAKE_HIP_ARCHITECTURES=gfx906 CMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++
  CMAKE_PREFIX_PATH=/opt/rocm-6.1.0 STRATA_ENABLE_DFLASH2=ON STRATA_HAVE_DFLASH2=OFF
  (PATH=/opt/rocm-6.1.0/bin first; ninja -C build-906 strata; exit 0, [39/39] Linking HIP executable strata)
- runtime-env ldd (the arbiter here; a bare ldd shows /opt/rocm-6.4.4 and is a false alarm):
  ```
libhipblas.so.2 => /opt/rocm-6.1.0/lib/libhipblas.so.2
libamdhip64.so.6 => /opt/rocm-6.1.0/lib/libamdhip64.so.6
librocblas.so.4 => /home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4
  not-found count: 0
  ```
  read with LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib
- the layout the harness boots: rpcw-hip/strata (sha-identical to strata-engine, asserted in SHA256SUMS)
  and rpcw-cuda/strata-expert-helper (sha-identical to the helper); diag_boot.sh boots <pin>/rpcw-hip/strata
  and asserts it against WANT_SHA = c10130e5254db89c913069dee6e9d7ca7ce88d87a00034153d824855003729e8
- W1 change this pin carries (vs the old pin's engine): the STRATA_DBG_FEAT routing dump is one file PER
  STAGE, {STRATA_DBG_FEAT}.{stage_lb_}, opened on first use (a map keyed by stage_lb_ on Impl, not a
  function-static), flushed at both chunk exits and closed in release(). Record format unchanged:
  4 x int32 header {l, pos, T, has_router_input}, then T*K u16 ids, then T*K u16 bf16 weights, then
  T*N bf16 router input only when has_router_input is 1. posl[64] stays static (stages' layer sets are
  disjoint, l is global).
- the ACTUAL per-stage file names on the DC shape (layer_split 30, gpu [0,1]): stage_lb_ is split_at[i]
  (generate.cpp:7456), so stage 0 has stage_lb_ = 0 and stage 1 has stage_lb_ = 30.  The window's files are
  therefore {STRATA_DBG_FEAT}.0 and {STRATA_DBG_FEAT}.30 - NOT .0/.1, which the package's s5 step 1 names.
  W6 must glob the .{stage_lb_} set, not assume .0/.1.
- default path byte-identical: every added line is inside the block gated at prefill.cpp:5034 on
  STRATA_DBG_FEAT / STRATA_DBG_ROUTE_OVERRIDE, or an empty-map walk. With both unset: no fopen, no
  fwrite, no fflush, no fprintf, no allocation, and the gated branch is the same untaken branch.
  lm_prepare refuses when STRATA_DBG_FEAT is set (:7681), so the default boot never enters the block.
- F2 repair carried by this engine (oracle APPROVE-WITH-CHANGES, commit 2bc3112b16): a failed fopen of the
  per-stage dump now prints one line to stderr naming the path and the stage -
  "STRATA_DBG_FEAT: cannot open the routing dump '<path>.<stage_lb_>' for stage N: the ids window will
  record nothing" - so an unwritable dump path is visible in the engine log instead of costing the full
  window in silence. The message string is present in this binary (strings, 1 occurrence). The open is
  attempted ONCE per stage: the attempt is keyed on the map entry's absence (feat_new), because
  m.feat_files[stage_lb_] inserts the entry and a bare "ff == nullptr" test would retry the fopen and
  re-print the line on every MoE layer of every chunk.
- CONSTRAINT (oracle F1) - ONE WINDOW = ONE BOOT, NO PROMPT-PATH REBUILD BETWEEN SENDS: the dump is
  opened "wb" and release() clears the map, so a prompt-path rebuild between sends (sp.reset at
  generate.cpp:12862/19737/19773) re-opens the same per-stage path with "wb" and TRUNCATES every earlier
  send's records. The parser would then see a short file, not a broken pos chain - a silent loss, not a
  torn-record signal. Not armed in this window: RACEIDS1 carries no --prefill-head-alias, so no rebuild
  occurs. Any future arm that rebuilds the prompt path mid-window must use a fresh STRATA_DBG_FEAT per
  send (or be fixed to open "ab" per stage after the first).
- harness (W3, DONE - bf81376c35): run_withinboot_repeat.sh no longer hardcodes this pin. Its
  PIN_DEFAULT/WANT_SHA_DEFAULT constants (:109-110) still name the old pin so a no-flag invocation is
  byte-identical, and --pin DIR + --want-sha SHA override them together; every pin site then reads the
  resolved values (the pre-boot engine sha, the pair-rule helper check, the strings checks, the boot
  config's .exe, the diag_boot positional args, and the post-boot /proc/<pid>/exe re-identity). This
  pin is booted by naming it, and diag_boot.sh asserts the same sha it is handed:
    --pin run/castagna-ab-pin-20261204-s2
    --want-sha c10130e5254db89c913069dee6e9d7ca7ce88d87a00034153d824855003729e8
    --want-helper-sha 2204741d231232d64752998894d6f33d998032195501212dbc608e20dd3168d1
  --want-helper-sha asserts the helper build the pair rule only prints (F5); without it the helper is
  trusted from this dir's SHA256SUMS by hand, which the runner itself never reads.
- evidence consequence: this is a DIFFERENT engine from DC-DC1, so the ids window's counters, walls and
  shas are comparable within that boot only, never against DC-DC1's records.
- no boot, no GPU run, nothing on :8009 was done to make this pin.
