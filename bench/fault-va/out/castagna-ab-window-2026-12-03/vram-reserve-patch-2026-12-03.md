vram-reserve patch 2026-12-03 02:40
what: --vram-reserve-mib 256->512, --vram-reserve-later-mib 192->818 in all 7 arm configs
why: the first run attempt 503ed every leg (A0/A1/A2, arm-independent). the -ab binary leaves 282/142 MiB VRAM free per card where the 2026-11-23 working engine left 400/434 with byte-identical args (73 flags, only the cache dir differs). the tg120k prefill expert staging fails below the working headroom: 'prefill: the expert source could not copy experts 189.. of layer 0' -> memory-class 503. the engine's own advice (#2065): add --vram-reserve-mib 512; its CUDA1 line: --vram-reserve-later-mib 818.
finding for the record: 'CUDA1: the layer split planned to keep 288 MiB free here after loading; 142 MiB are free, so 146 MiB went to something the plan did not count' — the -ab binary over-consumes vs its own plan. candidate: the a1 VRAM-underflow accounting bug.
pairing: identical on ALL arms incl. A0 — the A/B stays paired, the operator regime (greedy temp 0, n=2, tg120k, keep gate) untouched.
provenance: the runner test rows (first attempt) remain in window-progress.tsv as the failed-leg evidence.
