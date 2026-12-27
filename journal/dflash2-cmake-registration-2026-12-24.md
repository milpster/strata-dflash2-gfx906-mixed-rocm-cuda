# DFlash2 CMake registration of four host-only tests + compose device TU wiring (2026-12-24)

Scope: CMake only. No source or test-body edit, no runtime wiring, no allocation, no GPU runtime,
no prod, no network, no staging, no commit.

## Registered (both CMake paths, adjacent existing patterns)

| test | engine/CMakeLists.txt | engine/src/nemochonk/pack/CMakeLists.txt |
|---|---|---|
| test_dflash2_buffer_owner | guarded host-only block, binary in build root | nemochonk_add_test |
| test_dflash2_embed_stage | same | same |
| test_verify_commit_plan | same | same |
| nc_dflash2_compose_test | same | same |

The engine-level blocks keep the established `if(NOT TARGET x AND EXISTS ...)` guard, so a joint
configure that turns STRATA_BUILD_NEMOCHONK_PACK on registers each test once, from the pack suite.
All selector-writer additions (14 nemochonk_add_test lines, 11 guarded blocks in engine/CMakeLists.txt)
and every pre-existing test are preserved; the edits are pure insertions.

## Compose device TU wiring

`nc_dflash2_compose_device.cu` added beside `nc_dflash2_selector_device.cu` in the three places the
other nc_dflash2 device wrappers are listed:

| file | list |
|---|---|
| engine/src/nemochonk/CMakeLists.txt | `_nc_core_srcs` |
| engine/src/nemochonk/CMakeLists.txt | HIP `set_source_files_properties(... LANGUAGE HIP)` |
| engine/src/nemochonk/hip/CMakeLists.txt | `_nc_cu` |

Safe: the TU defines `dflash2_compose_forward` only (declared in its own .cuh), no other TU defines it,
and it calls only symbols already built into `nemochonk_core` (`dflash2_block_forward`,
`nc_dflash2_draft_embed_norm_bf16`). It compiles inside the real CUDA (sm_90) and HIP (gfx1100) build
graphs and as a direct `nvcc -arch=sm_80` object. Not added to `pack/CMakeLists.txt`: that list holds
pack-runtime sources only; the nc_dflash2 device wrappers have never belonged there.

## Validation (commands and full statuses in out/cmake_registration_20261224/commands_and_status.txt)

| tree | configure | build | ctest |
|---|---|---|---|
| build-nemochonk-cpu (pack, SIM) | 0 | 0 | 0, 5/5 (with fixture) |
| build-cpu-check (engine, CPU) | 0 | 0 | 0, 4/4 |
| build-both (pack + engine tests) | 0 | 0 | 0, 5/5, no duplicate names |

Concurrent change: `nc_dflash2_compose_test.cpp` was edited at 00:58:02 by another writer
(26903 B -> 27636 B). The object files this lane built (00:58:56 pack, 00:59:30 engine) are newer than
that edit, an incremental rebuild reports no work to do, and the hash is stable. Every ctest result
above belongs to the current file state.

Skips: no GPU runtime; full `nemochonk_core` archive build not run (object-level compile of the new TU
in all three device build graphs is the targeted check; static archives do not resolve symbols);
neighbouring suites not rebuilt or re-run.
