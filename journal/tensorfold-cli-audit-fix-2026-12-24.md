tensorfold CLI entry: independent audit ses_d5acec715ffeiT7PxDe1EScCW6 fixes, 2026-12-24
scope: engine/src/nemochonk/nc_main.cpp, engine/include/strata/nemochonk/nc_tensorfold_cli.hpp (new),
tests/terminal/test_nemochonk_tensorfold_flag.py (new). No chunker, no engine header change, no GPU run.

what changed
1 help text: dropped "generation is untouched" (false: capture copies 5 taps per forward and hard-fails some request
  shapes). Now says load-only = no DFlash2 drafting path => no draft token, and states the real effects: capture per
  direct forward, one forward must be ONE chunk of 1..--chunk, and until the capture-aware prefill seam lands the
  whole-prompt forwards of --chat/--prompt/HTTP --port and each --bench pp length above --chunk fail closed with
  "exceeds max_chunk"; the stdin --serve protocol does split by --chunk. Also the exit-2 combination rule and the
  40-block hidden=3072 single-GPU no-peer-device requirement.
2 rejection: --tensorfold-weights + (--mtp 1 | --mtp-dir | --mtp-gguf | --lookup N>0) exits 2. Placed after the
  argument loop (parse order independent) and before --info, tokenizer load and eng.load(). Decides on the parsed
  values (opts.load_mtp, opts.lookup_min_match), so a later --mtp 0 undoes an earlier --mtp-dir, i.e. what runs is what
  is refused; nothing is silently bypassed (the flags keep their parsed meaning, no overwriting).
3 both decisions moved into a CUDA-free header so an offline test can run them, not read prose.
4 tests rewritten: a driver compiled with -Wall -Wextra -Werror against the header really runs the accept/refuse cases
  (real checkpoint dir, dir without config.json, missing path, empty value, regular file, mtp/lookup/plain); the
  nc_main wiring, help wording and defaults stay pinned in the source since the loop cannot link without the engine;
  the host -fsyntax-only gate stays. New opt-in test runs a REAL built CLI when STRATA_NEMOCHONK_BIN is set.

measures (this box, 2x Radeon VII gfx906 + RTX 3080 laptop)
built a real HIP CLI: clang++ 6.1.0 -x hip --offload-arch=gfx906 -O1 nc_main.cpp + link against
verify_gfx906/build_hip/libnemochonk_core.a -> build-tensorfold-cli-nc/strata-nemochonk, sha256 4aea01b6. Its
argument loop was run: --help shows the new text; a bad dir exits 2 "not a directory"; --info --mtp 1 / --mtp-dir /
--lookup 2 all exit 2 with the combination error; --info alone gets past the guard and stops at params.json (exit 1);
--mtp 0 --tensorfold-weights gets past the guard and stops at the tokenizer (exit 1). No device call in any of these.

not run / limits
- no GPU execution, no model load, no real checkpoint, no capture on device: the tap/VRAM behaviour is unchanged and
  still unverified here.
- chunker intentionally absent (separate worker owns the seam); nc_main integration after that lands.
- HIP 6.1.0 link needs /opt/rocm/lib for libhipblas (rocblas xnack tree not wired in this ad-hoc link); a 6.1.0-only
  link of the same object fails at runtime with the libamdhip64.so.7 symbol clash, which is why the 6.4/7 userland was
  used for the smoke run only. This is a throwaway binary under build-tensorfold-cli-nc/ (gitignored), not a build.
