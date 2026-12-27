prefill seam wired into the CLI and HTTP long-prefill and image paths, 2026-12-24
scope: engine/src/nemochonk/nc_main.cpp, engine/src/nemochonk/nc_http_server.hpp,
tests/terminal/test_nemochonk_prefill_wiring.py (new), tests/terminal/test_nemochonk_tensorfold_flag.py (help pins).
Seam header and its test untouched. No CMake, no engine core, no brainfile, no GPU/prod/network/staging.

what changed
1 CLI: --chat/--prompt/--ids one-shot prefill, the --image chain (prefix, vision rows, [IMG_END], tail) and each
  --bench pp leg now call nc_prefill_tokens_chunked / nc_prefill_embeddings_chunked instead of one unbounded
  forward_tokens. prompt_end is absolute: prompt_ids.size() for text, prompt_ids.size()+img_toks+1 for --image.
  The CLI keeps its own host sampler (sample_logits on the last slice's logits), it does not use
  nc_prefill_sample_chunked.
2 HTTP /v1/chat/completions: split_pos branch, image branch and plain branch now use the seam.
  text_end = prompt_ids.size(); image_end = text_end + sum(vision tokens + 1) (capture on only).
  forward_and_sample stays the sampler: the request's single rng() draw is passed as NcPrefillSample.seed and
  reaches exactly the last slice, so the generated token and the rng state are unchanged.
  save_prefix_checkpoint still sits between the prefix segment and the sampled tail.
3 The image branch is one header helper, nc_http_image_prefill, with two paths:
  - tap capture OFF: the old order, call for call. Text up to [INST], then per image encode -> its rows ->
    [IMG_END], then forward_and_sample with rng(). Image k is encoded only when its turn comes, so a later encode
    failure still leaves the earlier forwards in the cache, and a zero-row image still makes its T = 0 engine
    call (a no-op without capture). prompt_end is text_end there, which the seam ignores.
  - tap capture ON: every image is encoded before the first forward, because the seam needs the absolute request
    end up front; a zero-row image skips its embedding segment (T = 0 is refused by the tap gate) and only
    [IMG_END] follows. An encode failure therefore forwards nothing.
4 CLI --image zero rows: skipped only when eng.dflash2_taps_enabled(), so the default path keeps the old T = 0
  embedding call.
5 Help text: the temporary "exceeds max_chunk" limit is gone because it no longer applies; it states that long
  prefills are split into slices of at most --chunk for --chat/--prompt, --image, --bench pp, --port and --serve,
  and that without the flag each forward stays one engine call.
6 --serve (run_serve) untouched: it already chunks by step_chunk = max(1, max_chunk), which satisfies the tap
  gate, and it has no hook consumer.

tests
tests/terminal/test_nemochonk_prefill_wiring.py
 - source pins: every whole-request forward in main() and in the server goes through the seam, decode stays
   single-token, the CLI has no nc_prefill_sample_chunked, four NcPrefillSample draws in the server, image helper
   paths, checkpoint ordering, serve loop unwired.
 - compiled and RUN driver 1 (fake engine with the real tap gate): capture off = one engine call per segment with
   unchanged arguments and no hook; capture on = contiguous slices, logits and greedy only on the last, one
   sampler call with the caller's seed; CLI image end arithmetic; zero rows called off / skipped on; a wrong end
   fails closed with "is before the segment end" and no token; overflow reported before any forward.
 - compiled and RUN driver 2 (includes the real nc_http_server.hpp, fake engine and fake encoder, -Werror): the
   default image path's exact call sequence t c e t c e t c e t s, and a byte-for-byte comparison of the new
   helper against a copy of the old code for three cases (no failure, first encode fails, second encode fails):
   same calls, same rows, same ends, same seed, same pos, same error, same rng state after. Capture on: all
   encodes precede the first forward, image_end covers every image, emit rows 3 + 2 with the zero-row image
   skipped, and an encode failure forwards nothing.

checks run (this box)
python -m pytest tests/terminal/test_nemochonk_prefill_wiring.py -> 9 passed
python -m pytest tests/terminal/test_nemochonk_prefill_wiring.py tests/terminal/test_nemochonk_tensorfold_flag.py
  tests/terminal/test_p2_diagnostics.py terminal/serve/test_nemochonk_kind.py
  terminal/tests/terminal/test_nemochonk_{fit,family,launch_plan,pack_flags}.py -> 148 passed, 1 skipped
g++ -std=c++20 -fsyntax-only nc_main.cpp -> 0; nc_unit_test.cpp (includes the HTTP header) -> 0
/usr/local/cuda/bin/nvcc -std=c++20 -arch=sm_86 -c nc_main.cpp -> 0
ROCm 6.1.0 clang++ -x hip --offload-arch=gfx906 -fsyntax-only nc_main.cpp -> 0
rebuilt throwaway HIP CLI, STRATA_NEMOCHONK_BIN=build-tensorfold-cli-nc/strata-nemochonk -> 10 passed
engine/build/prefill-chunk-check/test_prefill_chunk (the seam's own test) -> OK

current seam files (verified, the audit's sizes/hashes were stale)
engine/include/strata/nemochonk/nc_prefill_chunk.hpp 205 lines
  a7fec122ebec712df6fab245ca192ee5bd235910cb86a5f8d26742a0b6150ca7
engine/tests/nemochonk/test_prefill_chunk.cpp 1345 lines
  8a89364f60ac996b4862ba2843fed3f1e8e0a87e07f06ae84e58f1ce55ec862d
Both are another worker's in-tree change; this lane did not edit them.

not run / limits
- No GPU run, no model load: the tap contents and the VRAM delta of capture are still unmeasured here.
- Chunker internals untouched (another worker owns the seam); CMake registration of the seam test not added.
- Capture on only: a request whose image growth pushes prompt_end past max_ctx fails before the first forward with
  "prompt_end ... exceeds max_ctx" instead of the engine's context overflow mid-way. The default path is unchanged.

addendum 2026-12-24: --tensorfold-weights + --dump-taps now fails closed
Oracle caller review ses_d658a9e83ffeqRDEEMS1vexOgN: with capture on, --dump-taps writes only the first chunk of
the first forward (NcEngine::forward_input_impl dumps once, at done == 0, and never again), so a sliced prefill left
a partial parity artifact that looked complete.
1 nc_tensorfold_cli.hpp: new host-only decision nc_tensorfold_no_dump_taps_ok(dump_taps_dir, err), next to the
   drafting refusal. It refuses a non-empty --dump-taps with a sentence naming both flags, the slicing and the
   "partial parity artifact" reason, and returns true for an empty value.
2 nc_main.cpp: the same post-parse guard that already refuses --mtp/--lookup now also calls it, so it exits 2 after
   the whole argument list is parsed, before --info, the tokenizer and any device work, and in either flag order.
   --dump-taps still parses exactly as before (opts.dump_taps_dir = nx()); capture off is untouched, because
   --tensorfold-weights is the only CLI way to turn capture on.
3 help: the --tensorfold-weights block lists --dump-taps DIR among the exit-2 combinations with the reason; the
   --dump-taps line now states it keeps the first chunk of the first forward only and is not for the slicing path.

tests (tests/terminal/test_nemochonk_tensorfold_flag.py, now 12 tests)
 - driver case "dump": ACCEPT for an empty value, REFUSE for a path, with --dump-taps, --tensorfold-weights,
   --chunk and "partial" in the text.
 - source pins: the guard calls the new decision inside the dflash2 guard, --dump-taps parses unchanged, the parse
   arm comes before the guard, and the guard before tok.load_auto().
 - help pins for both new sentences.
 - real built CLI (STRATA_NEMOCHONK_BIN): refused in both orders with exit 2 and the message, the dump directory is
   never created, and --dump-taps alone still reaches the tokenizer load (no refusal).

checks
python -m pytest tests/terminal/test_nemochonk_tensorfold_flag.py -> 11 passed, 1 skipped (no binary)
  with STRATA_NEMOCHONK_BIN=build-tensorfold-cli-nc/strata-nemochonk -> 12 passed
the 8-file suite (wiring, flag, p2, kind, fit, family, launch_plan, pack_flags) -> 150 passed, 1 skipped
g++ -fsyntax-only nc_main.cpp -> 0; nc_unit_test.cpp -> 0
nvcc -std=c++20 -arch=sm_86 -c nc_main.cpp -> 0
ROCm 6.1.0 clang++ -x hip --offload-arch=gfx906 -fsyntax-only nc_main.cpp -> 0
real CLI: --dump-taps before and after --tensorfold-weights -> exit 2, no directory written; --dump-taps alone ->
  "ERROR loading tokenizer", no refusal; --help shows both new lines.
No engine, seam, CMake, brainfile, staging, GPU, prod or network work.

addendum 2026-12-24 B2: the dump's real scope, corrected
Audit ses_d5acec715ffeiT7PxDe1EScCW6 B2: the wording said the dump keeps "the first chunk of the first forward",
which is false for final_norm.bin. In NcEngine::forward_input_impl the artifacts are written at different points of
the one forward that is dumped (do_dump while !taps_dumped):
  embed.bin and block_NN_streams.bin  at done == 0        -> its FIRST internal chunk
  final_norm.bin                      at is_last_chunk    -> its LAST internal chunk, which sets taps_dumped
So a forward longer than --chunk mixes internal chunks and the content is chunk-dependent either way.
1 nc_tensorfold_cli.hpp: the decision keeps its name, signature and refusal (non-empty --dump-taps beside
   --tensorfold-weights still exits 2). Only the sentence changed: "writes one forward only, the first (embed and
   block streams from its first internal chunk, the final norm from its last): the dump would hold the first slice of
   the request and be partial".
2 nc_main.cpp help: --tensorfold-weights says "the dump covers one forward only, so a sliced prefill leaves only its
   first slice"; --dump-taps says "one forward only: its first internal chunk for embed and blocks, its last for the
   final norm, so a forward over --chunk is partial; not with --tensorfold-weights".
3 Guard behaviour and defaults unchanged: same post-parse guard, same exit 2, same "cannot be combined with
   --dump-taps", --dump-taps alone still parses and runs, capture-off untouched.

tests (tests/terminal/test_nemochonk_tensorfold_flag.py, still 12)
 - driver case "dump" also asserts "one forward only", "first internal chunk", "last", and that the wrong phrase
   "first chunk of the first forward only" is gone.
 - help pins hold the two new sentences and the --dump-taps block wording, and assert the wrong claim is absent
   from the whole usage text.
 - real built CLI: refusal in both orders, no directory written, --dump-taps alone unrefused, --help carries it.

checks
pytest tests/terminal/test_nemochonk_tensorfold_flag.py -> 11 passed, 1 skipped; with STRATA_NEMOCHONK_BIN -> 12 passed
8-file suite (wiring, flag, p2, kind, fit, family, launch_plan, pack_flags) -> 150 passed, 1 skipped
g++ -fsyntax-only nc_main.cpp -> 0; nc_unit_test.cpp -> 0
nvcc -std=c++20 -arch=sm_86 -c nc_main.cpp -> 0
ROCm 6.1.0 clang++ -x hip --offload-arch=gfx906 -fsyntax-only nc_main.cpp -> 0
real CLI both orders -> exit 2 with the corrected sentence, no taps directory; --dump-taps alone -> tokenizer load
No engine, seam, CMake, brainfile, staging, GPU, prod or network work.

addendum 2026-12-24 B3: docstring count, qualified reason, dump-alone assertion
Oracle ses_d658a9e83ffeqRDEEMS1vexOgN minor notes:
1 nc_tensorfold_cli.hpp header comment said "the two decisions here" after the third (dump) decision was added; it now
   says three and names all of them (checkpoint directory, MTP/lookup refusal, --dump-taps refusal).
2 The refusal sentence now says the reason applies when the prefill is sliced: "splits every prefill longer than
   --chunk into slices of at most --chunk ... for a prefill longer than --chunk the dump would hold only its first
   slice and be partial". Same function, same guard, same exit 2.
3 tests/terminal/test_nemochonk_tensorfold_flag.py module docstring updated to "the three decisions", and the
   built-CLI test now runs --dump-taps ALONE without --tensorfold-weights: no "cannot be combined", exit 1 at the
   tokenizer load (no tekken.json) which is before any device work, and no dump directory created. The driver case
   also pins the "longer than --chunk" wording.

checks
pytest tests/terminal/test_nemochonk_tensorfold_flag.py -> 11 passed, 1 skipped; with STRATA_NEMOCHONK_BIN -> 12 passed
8-file suite -> 150 passed, 1 skipped
g++ -fsyntax-only nc_main.cpp -> 0; nc_unit_test.cpp -> 0
nvcc -std=c++20 -arch=sm_86 -c nc_main.cpp -> 0
ROCm 6.1.0 clang++ -x hip --offload-arch=gfx906 -fsyntax-only nc_main.cpp -> 0
real CLI: tf+dump -> exit 2 with the qualified sentence, no taps dir; dump alone -> exit 1 "cannot open tekken.json",
  no taps dir; --help carries both lines.
No engine, seam, CMake, brainfile, staging, GPU, prod or network work.

addendum 2026-12-24 B4: guard comment naming both refusals
The comment above the post-parse guard in nc_main.cpp named only the drafting refusal; it now names both (step_mtp_*
abort and the partial --dump-taps dump) and still says the guard runs before --info, the tokenizer and any device work,
after the whole argument list, so flag order does not matter. Behaviour unchanged; re-checked the same suite.
