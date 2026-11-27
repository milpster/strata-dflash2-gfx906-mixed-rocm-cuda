# Review: --set-env allowlist extension @ 16cb4e43d7 (hash 0bba0475…) — CPU-only

Subject `16cb4e43d7806088f09efc768c27b850853a7b72`, `bench/fault-va/diag_boot.sh` only (+ its test),
on-disk == HEAD; sha256 `0bba0475b488b985ad63f820284385fe78067b1f6e74d9ba1afa2abd0d265931`.
No GPU, no boots, no port touch: prod on :8009 was left alone; only fixture-root dry runs and the
CPU suites ran.

## Verdict: APPROVE

| check | result |
|---|---|
| presence-only source | `prefill.cpp:3229` (`STRATA_PREFILL_TIMING`) and `:3482` (`STRATA_ENGINE_SPANS`) are `std::getenv(...) != nullptr`; also `:3314`/`:8649`. No value read anywhere. |
| allowlist/parse consistency | `SETENV_ALLOWED` has all six; the new arm `STRATA_PREFILL_TIMING|STRATA_ENGINE_SPANS` accepts exactly `1`, refuses anything else with the BY PRESENCE text; `*)` still refuses unlisted keys (exit 2). `STRATA_EXPERT_I8` is not admitted. |
| fail closed | `=0` refused exit 2 (checked manually: `STRATA_ENGINE_SPANS=0` -> exit 2, "BY PRESENCE"); unlisted `STRATA_TRACE=1` exit 2 (suite). |
| config carries the env | manual dry run: `W8-A-pp-r0.json` `.env.STRATA_PREFILL_TIMING="1"`, `.env.STRATA_ENGINE_SPANS="1"`; the suite needle reads the dry-run diff that carries them. |
| diff scope | allowlist string, one parse arm, tests only. No other behaviour touched. |
| suites | test_diag_boot **43/0** (`diag-suite-16cb4e43.log`), test_tg_ab **110/0** (`suite-16cb4e43.log`), static clean (`static-16cb4e43.log`). |

Minor, non-blocking: the refusal text cites `src/prefill/prefill.cpp` without the line numbers the
comment has; and the tests assert the knobs through the dry-run diff rather than reading the config
file (I checked the file directly for both). Neither affects the window.

The running window-s data stands: this change cannot have reached it (it only widens a refused
input list).
