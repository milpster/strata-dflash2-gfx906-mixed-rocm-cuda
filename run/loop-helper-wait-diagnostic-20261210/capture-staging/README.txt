capture staging for the helper-wait diagnostic run (v3)
base 8d5e967d1b; diagnostic engine sha256 5eea5359d97b27b825a4d0cfd7b92a8c220b7c4229ebe368be22c3098eafa6d5
helper (unchanged release) sha256 bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b
nsys 2025.5.2.266 at /usr/local/cuda/bin/nsys; no "finalize" command in this version (use stop + export).

files
  A_boot_chain_facts.txt       how the helper, engine and launcher start and stop (file:line)
  B_decode_window_markers.txt  engine-log lines that bracket the decode window
  C_helper_nsys_shim.sh        helper-path wrapper: verifies nsys + helper sha, then nsys launch
  D_capture_sequence.sh        controller: wait markers, nsys start/stop, sqlite export
  E_summarize_capture.py       two modes: engine helper-wait records; nsys sqlite CUDA spans
  F_preflight.txt              read-only checks that must pass before a live capture
  G_run_arm_integration.txt    exact run_arm/runner integration points and flags
  tests/                       synthetic fixtures + selftest for E

strict limits (plain)
  - This directory is staging only. Nothing here was executed against GPU, engine, helper,
    service, port 8009, /health or nsys-with-CUDA. Only E was run, on synthetic fixtures.
  - nsys adds CUPTI overhead to the helper. Any helper/engine duration from a captured run is
    diagnostic, not a tok/s measurement; never quote it next to a clean baseline.
  - nsys and engine timestamps live in different processes and clocks. at_ms in the engine
    records is steady_clock of the engine; nsys spans are its own clock. Correlate by order and
    by the decode-window markers, never by subtracting timestamps across processes.
  - The helper-wait record is decode-tier only (prompt uses finish_prompt). A prefill-only
    capture yields no records; that is expected, not a failure.