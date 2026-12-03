JOURNAL 2026-12-03 - within-boot repeat window (divergence lane) - setup only

WHAT
Two files, code only, no boot and no GPU work:
  run_withinboot_repeat.sh  one pinned boot, four identical sends, analysis, stop
  analyze_withinboot.py     read-only analyzer: per-chunk prefill counters + response shas
  test_analyze_withinboot.py  self-test on a synthetic elog (22 checks)
Spec: oracle-review-arms-divergence-map-2026-12-03.md sections 3, 4, 8, 9.
Pin: run/castagna-ab-pin-20261203-fix1, engine sha256 28c318602f3461... (the 14 window legs).
Arm config: castagna-ab-window-2026-12-03/configs/A1.json (carries STRATA_PREFILL_TIMING=1).

DRIVER FACT (confirmed by reading, not assumed)
ab9_driver.py:352  runs = 2 if a.kind == "tg" else 1
ab9_driver.py:364  for i in range(runs):  -> post() twice with the same body
so one driver call = 2 requests; the window makes two calls: run1 = cold + warm, run2 = warm + warm.

MEASURED CONSTRAINT FOUND WHILE READING THE SPEC'S OWN LOG
A warm request prints NO per-chunk prefill counters. In records/A1-r2 the req1 window
(32065..35163) holds zero "chunk N gpu=G MMQ groups" lines; it prints only
"prompt 119919 tokens = 119914 reused + 5 read".
Consequence: the counter detector (the primary one in the review) is defined on the COLD send
inside a boot. The warm-to-warm comparison is carried by the response shas, which is exactly the
TESTPREFAULT discriminator (one boot, four sends, three different warm replies). The analyzer
reports a pair with a warm member as NOT COMPARABLE instead of as equal.
Same constraint in records/TESTPREFAULT (re-run of the analyzer over it): 6 sends, 4 warm,
4 distinct warm shas -> warm-to-warm DIVERGENT.

VALIDATION (CPU only, prod stayed up on :8009, nothing stopped or started)
  bash -n run_withinboot_repeat.sh                                  exit 0
  py_compile analyze_withinboot.py test_analyze_withinboot.py       exit 0
  test_analyze_withinboot.py                                        exit 0, 22/22 PASS
  run_withinboot_repeat.sh --dry-run (prod live, health 200)        exit 2, REFUSED by the quiet check
  dry-run print path (throwaway copy, probe stubbed to 000)         exit 0, full sequence printed
  the jq rewrite against A1.json                                    exit 0, normalized diff empty
  diag_boot.sh --dry-run on the rewritten config                    exit 0, engine MATCHES, helper present

NOT RUN
No boot, no send, no stop. The window itself is the parent's to run, with prod stopped first.
