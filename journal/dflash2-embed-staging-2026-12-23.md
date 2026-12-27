2026-12-23 DFlash2 draft embedding staging helper (host header + host test only)

Scope: host-only (CUDA-free) staging of the 16 BF16 draft embedding rows that feed
nc_dflash2_draft_embed_norm(). New files:
engine/include/strata/nemochonk/nc_dflash2_embed_stage.hpp and
engine/tests/nemochonk/test_dflash2_embed_stage.cpp. No CMake edit by this lane, no
allocation, no runtime/loader/engine wiring, no device code, no GPU, no prod, no
network, no staging, no commit. (CMake registration was added later by the CMake owner
and is recorded at the end of this file; the source hashes below are likewise the
original ones and are labelled SUPERSEDED.)

Pinned reference: tensorfold_pin/engines/vulkan_tf/src/nemochonk_dflash2.zig:323-326
(id_sl[0]=pending, @memset(id_sl[1..n], c.mask)) and :330-340 (embed_norm dispatch:
ids slot 0, tok_emb slot 1, in_norm slot 2, resid 3, x 4, (n,h) 5, eps 6, grid (n,1,1));
mask_token_id from nemochonk_dflash2_config.zig:135.

Reused instead of duplicated: dflash2_gather_embedding_row() and
Dflash2EmbeddingSource (nc_dflash2_weights.hpp) for all qtype row access;
dflash2_buffer_detail::validate_published_geometry() (nc_dflash2_buffers.hpp) for the
published geometry; dflash2_draft_detail::size_mul_ok/ranges_overlap
(nc_dflash2_draft.hpp) for extent and alias checks; nc_qtype_row_bytes/nc_qtype_name
for the table row geometry; nc_dflash2_draft_embed_rows/nc_dflash2_draft_embed_bytes
for the 16-row extent (static_assert ties the rows to nc_dflash2_block_size).
No existing 16-row staging helper existed: nc_engine.cu stage_token_embeddings() is a
runtime method over Ids tokens of arbitrary T with no validation, no mask rows, no
aliasing or qtype policy, and it is CUDA-side; it was not modified.

API: dflash2_stage_draft_embedding_rows(cfg, table, pending_token, emb_rows,
emb_row_capacity, f32_scratch, err). Fills row 0 = pending token and rows 1..15 =
cfg.mask_token_id.

Validation fail-closed before the first output write: published geometry + block_size 16;
non-null output with >= 16 row capacity; non-null table, supported qtype, table
hidden_size/vocab_size equal to the config, row_bytes == nc_qtype_row_bytes(qtype,
hidden); pending_token and mask_token_id in [0, table.vocab_size) (rejected, never
clamped); f32 scratch >= hidden_size elements for non-BF16 tables (never resized, so a
pre-sized scratch keeps the call allocation free); pairwise disjointness of staged rows,
f32 scratch when used, and the two accessed table rows (pending row and mask row,
unclamped). Extents use the existing overflow-checked arithmetic; with published
geometry pinned those products cannot overflow, so those guards are defensive and no
test can reach them. Input/table/output capacity, qtypes, in-range token policy and
aliasing are all covered by tests.

Documented rounding difference: BF16 tables are memcpy'd verbatim, bit-identical to the
pinned BF16 read; every other supported qtype (F32, F16, Q8_0, Q2_K..Q6_K, Q4_0..Q5_1,
MXFP4_BLK) is dequantized to F32 and rounded once RN-even to BF16, which the pinned
kernel never does, so non-BF16 rows are not bit-comparable with pinned output.

Verification (offline CPU only):
- g++-15 -std=c++20 -O2 -Wall -Wextra -Werror: compile 0, run 0, PASS 1/9..9/9
- g++-15 -std=c++17 -O2 -Wall -Wextra -Werror: compile 0, run 0, PASS
- g++-15 -std=c++20 -O3 -Wall -Wextra -Werror: compile 0, run 0, PASS
- g++-15 -std=c++20 -O1 -g -fsanitize=address,undefined: compile 0, run 0, PASS
- clang++ -std=c++20 -O2 -Wall -Wextra -Werror: compile 0, run 0, PASS
- header standalone (-fsyntax-only, -Woverflow): exit 0
- existing CPU CMake tree (/mnt/srcds/land-nemochonk/verify_st/build-cpu-check) full
  build exit 0 (664/664); ctest -R 'dflash2|nc_dflash2|SI_SECRET' 13/13 passed, so no
  regression in the neighbouring DFlash2 host tests; nc_dflash2_draft_test exit 0.
- gcc-15 flags match strata_warnings + STRATA_WERROR (-Wall -Wextra -Werror).

Not verified: device launcher behaviour (out of scope); the header does not check
consumer alignment beyond the uint16_t element, so a device launcher for the same rows
additionally needs 8-byte alignment for its 4-channel BF16 groups, which stays a
documented caller precondition. Test was not registered in CMake at the time of this
lane (it was explicitly barred from CMake edits) and was validated out-of-tree only.
Registration has since happened — see the audit recheck section below for the current
targets.

Source hashes (sha256) of the ORIGINAL lane revision — SUPERSEDED, these are not the
current files; current evidence hashes are in the audit recheck section below:
- engine/include/strata/nemochonk/nc_dflash2_embed_stage.hpp b5f82ddc63dad9c5c682b82a17bff500188bcf4ea51dacb9a44d17f026bcc077
- engine/tests/nemochonk/test_dflash2_embed_stage.cpp a9f72a16f0be185b83a62b7657060b2aff682c6efd809fba5678681fe01b84f1
  (both re-hashed after the final edits of that lane; the hashed content is what the
  last green run above compiled and executed. Current: header bbed2384..., test
  64a114e7..., see the recheck below.)
Reused files verified unchanged at that time (original values — SUPERSEDED wherever
another lane has edited the file since; current include-chain hashes are in the recheck
section): nc_dflash2_draft.hpp ac95036218c3afe0ae0308c6995b40a9f8be84e6aa4f298bc434b18e95f3521f,
nc_dflash2_buffers.hpp e755574bb3bfea4c1eeb81a7abc09a8328e63f93a5a46a7dc7207b4ff7363262 (now 8f0992e2...),
nc_dflash2_hproj_plan.hpp 49ea5691b3c2907033cb838171990424132ed1408f888aee22d895de78555f30,
nc_dflash2_config.hpp 39584398b284a40654f131811e9b3bb7f05361b738ba80ac7bf133b75eaa2323 (now a54366b1...),
engine/CMakeLists.txt 5d2da1ce76e3b4eccc188fc7d781a815055cd39fdc1bb6fb4d0dfd16f1450234 (now 8d2b99b9..., test registration added),
pack/CMakeLists.txt 3c3351b47fdaf96d8ac1cced1277b73bd7762526b1ec266a6aa3a7c67ebfb1d6 (now 7c3de605..., test registration added).
nc_dflash2_weights.hpp is a0455c92... in this worktree (parent record rev 8 listed an
older value from its own edit); this lane did not modify it — only read
dflash2_gather_embedding_row / Dflash2EmbeddingSource / dflash2_embedding_qtype_supported.

Test sections as of this ORIGINAL lane revision (the recheck below revises section 3's
oracle, section 4's comment, section 7's alias layouts and mask policy, and section 8's
exact-size case; the 9-section count is unchanged): 1 pending/mask rows, 2 BF16 verbatim
bits, 3 non-BF16 single RN rounding, 4 F16 and Q8_0 through the shared dequant path, 5
null output and short capacity, 6 unsupported qtype/row size/table shape/null
table/config geometry, 7 out-of-range ids (never clamped) plus output-table,
output-scratch and scratch-table aliasing including single-row (pending-only and
mask-only) alias cases with a clean-layout control, 8 scratch capacity and no resize of
a pre-sized scratch, 9 the staged rows accepted directly by
nc_dflash2_draft_embed_norm with an exact F32-widened resid.

2026-12-23/24 audit recheck (independent ses_d5af195f1ffe9Zz0RoHVzguxsA)
  Header changes (engine/include/strata/nemochonk/nc_dflash2_embed_stage.hpp):
  - Supported mask policy added: cfg.mask_token_id must be 999 after the [0,
    vocab) range check. Justification, verified from source: pinned Config default
    is mask: u32 = 999 (nemochonk_dflash2_config.zig:24), the pinned loader reads
    mask_token_id from the checkpoint (:135), the published config carries 999
    (out/fixture_config.json:12, engine/tests/nemochonk/test_dflash2_config.cpp:80),
    and the only path that reaches this helper's consumer pins it
    (nc_dflash2_block_wrapper.hpp:295-296, called per layer by
    nc_dflash2_compose.hpp:297 and nc_dflash2_block_device.cu:100). Dflash2Config
    defaults mask_token_id to 0 (nc_dflash2_config.hpp:71), so an unset or stale
    config would otherwise stage table row 0 silently. Range checks stay first, so
    an out-of-range id still reports the range, and a valid 999 config is
    unaffected.
  - Alias checks now call the shared dflash2_buffer_detail::ranges_overlap()
    (nc_dflash2_buffers.hpp:152-166) instead of
    dflash2_draft_detail::ranges_overlap(). Same half-open semantics for these
    extents plus the wrap guard that treats an untrustworthy extent as
    overlapping, so it fails closed; the header already included buffers.hpp, so
    no new dependency. dflash2_draft_detail::size_mul_ok is unchanged.
  - Doc block updated: mask policy rationale, the shared overlap helper, and the
    pinned Config default named as evidence.

  Test changes (engine/tests/nemochonk/test_dflash2_embed_stage.cpp):
  - Test-side f32_to_bf16() deleted. The bulk comparison now uses the real
    nc_dq::f32_to_bf16_rn() (nc_gguf.hpp:205-211) reached through the weights
    header, and the independent oracle is a set of literal F32 bit patterns with
    literal expected BF16 results: 0x3F802000->0x3F80, 0x3F808000->0x3F80 (tie to
    even), 0x3F818000->0x3F82 (tie to even up), 0x3F80FFC0->0x3F81 (truncation
    gives 0x3F80), 0x7FC00000->0x7FC0 and 0xFFC00000->0xFFC0. That also covers the
    NaN branch the old duplicate omitted.
  - False F16 comment removed: values 1+k/1024 are F16-exact but only every eighth
    is BF16-exact, so the two F16 expectations are stated as literal BF16 results
    (1.0 -> 0x3F80, 1+1023/1024 -> 0x4000 carrying into the exponent).
  - Alias cases rebuilt for the pinned mask id: one buffer holds sample table rows
    0..999 plus slack, so the mask row 999 stays inside the allocation. Cases:
    pending row 0 aliasing staged row 0 with the mask row outside; mask row 999
    aliasing the last staged row with pending outside; and a control that stages
    the same buffer entirely past the table. The old cases drove the mask id to 0/1
    to build small layouts and no longer apply.
  - Added coverage: mask == pending (999) stages 16 identical rows; mask 0 and
    mask 998/1000 are rejected as unsupported; scratch sized exactly hidden is
    accepted and not resized or reallocated.
  - Section 7 footer text updated to state the enforced range plus supported id.

  Evidence (out/embed_stage_validation/probe_recheck_20261224, retained):
  source_sha256.txt binds both sources at run time; every compile log carries the
  compiler banner, the exact command, the source hashes and the binary sha256;
  every run log is hashed into its compile log. Statuses: gcc-15 15.2.0 C++20
  -O2 -Wall -Wextra -Werror 0/0; gcc C++17 0/0; gcc -O3 0/0; gcc ASan+UBSan 0/0;
  clang 21.1.8 C++20 0/0; clang ASan+UBSan 0/0; header double include
  -fsyntax-only -Woverflow 0. Zero-regression direct builds+runs 0 for
  test_dflash2_buffers, test_dflash2_config (needs NEMOCHONK_TEST_FIXTURE_DIR,
  now passed), test_dflash2_weights, test_dflash2_taps, test_dflash2_ring_state,
  test_dflash2_head_plan, test_dflash2_hproj_plan, test_dflash2_hproj_launch,
  test_dflash2_selector_launch, test_dflash2_buffer_owner, nc_dflash2_absorb_test,
  nc_dflash2_block_test, nc_dflash2_head_test, nc_dflash2_draft_test. Existing CPU
  tree ctest -R 'dflash2|nc_dflash2|SI_SECRET' exit 0, 13/13 passed (existing
  binaries, not rebuilt by this run).
  Exception, not caused by this change: nc_dflash2_compose_test compiled and ran 0
  at 00:37, then stopped compiling while another lane rewrote
  nc_dflash2_compose.hpp (hash changed 45a4c17f -> 539f0f4c within a minute) against
  a test that still reads removed Dflash2ComposeState fields. Neither the staging
  header nor its test includes the other, so there is no dependency edge;
  probe_recheck_20261224/notes.txt records this.
  Mutant checks (run_mutants.sh, logs retained): removing the mask policy, the
  table alias check or the scratch alias check each compiles and fails the test —
  4, 6 and 1 assertion failures respectively. (mutants.txt records 5, 7 and 2
  because that counter matches '^FAIL' and also picks up the trailing
  "FAILURES: n" summary line; the assertion counts above are the corrected ones.)
  So the new checks are exercised, not dead code.

  Supersession: out/embed_stage_validation/probe/validation_summary.txt recorded
  hashes 5f6d54a2.../eba6d215... that match no file (an earlier revision) and is
  marked superseded; its five run logs are byte-identical and carry no compiler
  banner, so they prove no per-configuration claim. The buffers.hpp note in that
  summary (e755574b...) is also stale: the file moved to 5c1adaa8... and then
  8f0992e2... while other lanes edit it, and this header is revalidated against
  the current revision at every run (see the include-chain hashes above).

  Hashes sha256: header bbed23845f9d25cb7b4a21baff6bb7b1a7b9b4a0b4a01a220d0fb7578fafeb27;
  test 64a114e785f3ff22a69d38f021c62e15221b047761568e8eba2833184648ad80.
  Include chain bound at the final run (probe_recheck_20261224/source_sha256.txt,
  stable for the duration of that run, include_chain_stable=yes):
  header bbed2384..., test 64a114e7...,
  nc_dflash2_config.hpp a54366b1b0822c69f2b2964bdeeaca7a650bebe3fda7f1ca09d9788012a0eaae,
  nc_dflash2_buffers.hpp 8f0992e2efe2ad0c028f8af6bd43964c4e775e14acd7e161ffed4aa100fdc3db,
  nc_dflash2_draft.hpp ac95036218c3afe0ae0308c6995b40a9f8be84e6aa4f298bc434b18e95f3521f,
  nc_dflash2_weights.hpp a0455c9272ffcb9579496913a49c2ba754d87c55e547564f43cff5f18343cc71,
  nc_dflash2_block_wrapper.hpp 4663de8a55949decd6b4949f1e2bd847728f83626350477646444b5518a7d397,
  engine/src/nemochonk/nc_gguf.hpp 026abc45563a51a8442fab86fff38ced1ffad46a92f412db88d98a29568f3225.
  Other lanes are actively editing nc_dflash2_config.hpp and nc_dflash2_buffers.hpp:
  during an earlier attempt config.hpp was momentarily inconsistent
  (read_final_logit_softcapping arity) and two cases captured that snapshot, so the
  whole matrix was re-run after the file settled. The header only calls
  validate_published_geometry() and the shared ranges_overlap() from buffers.hpp and
  compiles and passes against this revision.
  No CMake edit by this lane at recheck time (grep embed_stage in the four
  CMakeLists = 0 then), no GPU, prod, network, staging or commit. Test registration
  was still pending at that point because CMake was owned by the selector writer.

  Registration closed (after the recheck, verified 2026-12-24, no edit by this lane):
  - engine/CMakeLists.txt:1583-1595 adds target/test test_dflash2_embed_stage in the
    same guarded pattern as its siblings (cxx_std_20, strata_warnings, MSVC defines).
  - engine/src/nemochonk/pack/CMakeLists.txt:336 nemochonk_add_test(test_dflash2_embed_stage).
  - pack is added at engine/CMakeLists.txt:1365, before that test block, so the
    if(NOT TARGET ...) guard correctly skips the engine copy when the pack suite
    created the target. There is no double registration; the two configures are the
    same single test (audit: #285 cpu, #330 pack).
  - CMake hashes now: engine/CMakeLists.txt 8d2b99b9a5d2ab7961c8b08831b37bd6eb4b2ef304a9ed443bcf16065d27ef50,
    engine/src/nemochonk/pack/CMakeLists.txt 7c3de6055a9b29f6bdecdf9a4f705c8a27a3ea4e48e8ce82d5090ac72e102412.
  - Source files are unchanged by the registration: header bbed2384..., test
    64a114e7..., matching the recheck evidence. Independent audit configured, built
    and ran the registered targets green (its own build trees; not re-run here).
