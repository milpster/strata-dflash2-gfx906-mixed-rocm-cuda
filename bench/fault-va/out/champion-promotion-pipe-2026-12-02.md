# Champion promotion: STRATA_PREFILL_HELPER_PIPE=1 (2026-12-02, 17:06)

Operator order ("promote s3 to champion", 17:04, after the stage-3 confirmation window). The change: exactly one env addition to the live champion tuple — STRATA_PREFILL_HELPER_PIPE=1 (the helper's async claim lane). Config: prod-config-champion-20261202-pipe.json, byte-identical to prod-config-champion-20261201-ports.json except that key and the provenance fields (diff verified at promotion time).

Measured basis (bench/fault-va/out/helper-stage3-window-addendum-2026-12-02.md, same-day same-driver, fresh boot per cold leg): s3 = PIPE alone, no Q8_K, DEEP_TOK 2048. Never worse than the bare tier (the previous champion) anywhere measured — dec144k, tg120k (n=2), tg200k (n=2). Best at 200k ctx: PP +1.7% (589.9 vs 587.0 mean), read -1.7% (342.9 s vs 344.6), TG +10.4% mean (35.6 vs 32.9, wide spread: 31.9/39.2). At 120k a wash. The tier-vs-tier-off TG gain at 120k (+18-19%) is the tier's, confirmed n=2.

Verification (parent-run, 17:06-17:10): the pair supervisor booted prod on the new config; healthy on :8009; a real completion probe passed (reply landed, finish length 16); the engine environ read directly: STRATA_PREFILL_HELPER=1, STRATA_PREFILL_HELPER_TIMEOUT_MS=600000, STRATA_PREFILL_HELPER_PIPE=1, STRATA_EXPERT_HELPER_Q8K absent — exactly the s3 lever set. Engine binary unchanged: run/candidate-pin-20261201-upstream-ports (pid 4092553). The prod sampler re-armed at 1 Hz against the supervisor state file, fresh samples confirmed.

Rollback: one boot to prod-config-champion-20261201-ports.json (STRATA_PROD_CONFIG=... bash launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh).
