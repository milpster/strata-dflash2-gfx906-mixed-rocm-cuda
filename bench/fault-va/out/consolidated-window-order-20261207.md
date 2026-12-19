# Consolidated prod-down window order (2026-12-07 evening; the single doc the window opener follows)

Each leg's details live in its per-domain runbook - this doc fixes the ORDER and the gates only.
Leg-shape authorities: p2a-gpu-confirm-window-runbook-20261207.md, p8-gpu-window-runbook-20261207.md,
w2-parity-window-runbook-20261207.md (the corrected control-arm shape + the H1-H8 leg protocol).

## WHEN THIS WINDOW MAY OPEN
- The two fixer lanes have returned AND their oracle re-reviews are APPROVED:
  B1+B2 registration fix (ses_db08190ad) + the diag_boot --set-arg hardening (ses_db076c51b).
  (If an oracle verdict is pending at the moment both fixers are back, the window waits for it.)
- No subagent mid-turn rides prod (the family-comparator lane must be done; prod-down mid-turn
  kills it with ConnectionRefused).
- Operator promotion rule: nothing here promotes anything - every result lands as journaled
  measurements; the operator decides every promotion and the prod-down window itself was
  operator-authorized.
- THE GO/NO-GO CHECK, immediately before stopping prod: run
  bash bench/fault-va/window-readiness-manifest-20261207.sh
  (persisted 2026-12-07 23:5x-23:6x; 21 artifacts + the 3 digest gates + prod health; it exits 0
  only when everything is green - it must print VERDICT: READY before the stop scripts run).

## THE ORDER
0. PRE-WINDOW: journal a boot-state confound note (swap residue, page cache, game running).
1. STOP PROD through the on-disk scripts ONLY: stop-prod.sh (TERM the supervisor via its state
   file first), then verify port 8009 free + 20 s quiet. NEVER inline pkill -f / pgrep -f.
2. P3-A (the chain-bench pre-check, router_chain_bench OOMs against the live engine - that is
   why it is window-only): ./build-906/router_chain_bench 2 20 (positional T + reps; ONE
   invocation prints mode rows 0..7; the floor is the MODE-0 row). P3-B bracket vs the floor;
   P3-C only if above. At the floor = REFUTED and closed.
3. P8-3: the fused_gr bench + the N4 same-reference check (pre-verified from code: on HIP the
   default resolves to the fast kernels - confirm at window time per the runbook).
4. P8-4 A/B via the proven tps-leg candidate-pin + own-boot pattern (fresh build 37963ec2d8584560;
   same driver protocol) + the abort-check sync-cost falsifier. THE TWO ARM BOOTCFGS ARE AUTHORED:
   bench/fault-va/out/gpu-window-20261207/bootcfg/p8ab-hc-persist-on-boot.json (arm A, env
   STRATA_HC_PERSIST=1) and p8ab-hc-persist-off-boot.json (arm B, the knob ABSENT) - validated to
   differ by EXACTLY one env key, exe = the digest-frozen p8ab pin engine, --serve/--port absent
   from the args (diag_boot adds them); the knob is NOT on the --set-env allowlist so the config
   env is the only route (presence+truthy parse, fused_gr.cu:3622). F5 S0-SPINE NUMBERS ride this boot: env-only
   STRATA_SPEC_COST=1 STRATA_VERIFY_PROFILE=1, the 20-prompt set - the n4/n8 per-round numbers
   are the P2b go/no-go input (NOT the microbench; B6: whole-round thresholds can spuriously
   fire). THE FIRING MECHANISM: quant_quality.py prompt mode (the proven campaign route) - per arm a config derived from the prod tuple + the arm flags (--spec N --spec-min-p 0 --draft-conf 0 + the two env vars), n=3 boots, the 20 pre-tokenized prompts as raw-id GEN stdin lines, QUIT -> the end-of-run summary prints the per-T readout (window cost ms/round + GPU stages per window width + the spec cost table); READOUT CAPTURE FIXED 2026-12-08: that summary rides STDOUT and the driver used to DISCARD it at QUIT (p.wait() on an undrained pipe) - tools/quant_quality.py now drains after QUIT and writes <out>/summary.txt per arm (fake-engine smoke-verified: all three line classes captured); the boot is a --serve STDIN-RESIDENT session (engine_args() itself adds --serve, tools/quant_quality.py:99; no --port rides the args so NO port binds - the 8009 rule governs ports and is not implicated; the GEN/DONE/QUIT protocol rides the serve stdin path). THE 20-PROMPT SET IS PINNED: data/quant_quality/v1/ (5 segments code/docs/english/
   multilingual/agent x 4 lengths 256/512/768/1000 = 20; the pre-tokenized set.ids.json is
   committed with the set - no tokenizer dependency at window time; tools/quant_quality.py
   :197 PROMPT_LENS (post the 2026-12-08 capture patch); the materialized precedent: quality/out/prompt-0218-F/first.0..19). THE EXACT INVOCATION (one per boot - DISTINCT out dirs per boot, or each boot's
   summary.txt OVERWRITES the last and the driver unlinks first.* on re-entry into the same dir):
     for N in 1 4 8; do for B in 1 2 3; do
       python3 tools/quant_quality.py prompt \
         --config bench/fault-va/out/f5-s0spine-configs/f5-arm-spec$N.json \
         --out bench/fault-va/out/f5-s0spine-arms/spec$N/boot$B \
         --ids data/quant_quality/v1/set.ids.json
     done; done
   (NO --env needed: STRATA_SPEC_COST=1 + STRATA_VERIFY_PROFILE=1 already ride the configs' env
   blocks - JSON-verified 2026-12-08; --lens defaults to all four lengths = the 20 prompts; each
   boot's readout lands in its own summary.txt with stderr.txt + index.json beside it; --min-free-gb
   keeps its 16 default - prod is down at this point).
5. W2 ROUTE-C LEGS (the corrected shape): arm 1 = GEN_ANCHOR=1 + STATE_HASH=1 + CKPT_REREAD=1 +
   DISK_BEST_TRACE=1 + --set-arg=--adapt-swaps=0; arm 2 (control) = GEN_ANCHOR=0 + the SAME
   three instruments + the SAME --set-arg. THE VEHICLES: leg 1 = ab9_driver --prompt-file
   <pp239k corpus, sha 210b16b3...> --text-out <reply> (a single user message - correct for
   leg 1); leg 2 (after the re-boot) = bench/fault-va/w2_leg2_body_20261207.py <corpus>
   <leg-1 --text-out reply> | curl POST /v1/chat/completions -d @- (the FAITHFUL multi-turn
   body - the driver cannot send it; verified live HTTP 200). THE ROUTE-C CONFIG IS PINNED: arm 1 IS
   the on-disk bench/fault-va/out/diag/configs/W8-A-pp-r0.json (verified by JSON read: all four env
   keys =1 + the args tail --adapt-swaps 0); arm 2 = the SAME diag_boot route with
   --set-env STRATA_GEN_ANCHOR=0 (only the treatment value differs). THE VERDICT LINE IS THE DISK RESTORE LINE (not the
   RAM park); the same-L gate is explicit and manual; evidence segmented on "engine started:";
   the re-boot goes through port_ab_boot.sh --pair-child with the H1 MANUAL post-boot checks
   (the /proc environ keys + the /proc cmdline argv proof + the P_CONFIG sha). The W2 tps
   numbers are NEVER the 2*lent verdict (that has its own prod-shaped measurement, +4.24%).
6. THE gdn_rec_head RAM-free benign-confirm leg (the known host-RAM malloc class; one run with
   prod down, expect PASS).
7. RESTORE PROD via launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed-anchor-armed.sh (engine
   6e2b48f4): verify the boot line + the pin sha BEFORE detaching, then re-check the pin path
   after (the standing pin-binary watch). NEVER launch-prod-swift15-* (STALE; crash-loops).
8. JOURNAL + PUSH each leg before moving to the next.

## DECISIONS THE WINDOW FEEDS (all operator-visible)
- P2b go/no-go per F5 (the S0-spine n4/n8 >= 5% + no TG regression).
- P3 refutation-or-open (the mode-0 bracket).
- P8 A/B verdict vs the +1.5% TG bar (the 6h soak is a separate operator decision).
- The W2 parity verdict (identical mount-boundary hash at the same L on both arms).

## THE P8-4 CANDIDATE-PIN RECIPE (pinned 2026-12-07 22:3x; the window opener runs these)
The two P8-4 arms boot from a fresh candidate-pin dir holding the fresh build + the champion
helper. The engine source IS the worktree binary (digest-verified this evening):
  /mnt/srcds/Strata-wt-helper-ipc/build-906/strata          sha256 37963ec2d8584560... (the fresh build)
  /mnt/srcds/Strata/run/candidate-pin-20261201-upstream-ports/rpcw-cuda/strata-expert-helper
                                                             sha256 9d16742d5f30e9c1... (the champion helper)
ALREADY CREATED (2026-12-07 22:4x, CPU-only, journaled b25d8f9836): run/candidate-pin-20261207-p8ab
exists with both binaries + SHA256SUMS + a NOT-a-promotion README - THE OPENER SKIPS CREATION and
goes straight to the verify. (The recipe, for a future re-creation: mkdir rpcw-hip + rpcw-cuda,
copy the two binaries, sha256sum into SHA256SUMS, a NOT-a-promotion README - the proven
candidate-pin-20261201-upstream-ports structure.)
VERIFY at window time (before either arm boots): the digests in SHA256SUMS re-read 37963ec2...
and 9d16742d...; THEN boot each arm through the proven tps-leg route (own boot, /proc identity
assertion, response-sha exact match) - never the prod launcher.
