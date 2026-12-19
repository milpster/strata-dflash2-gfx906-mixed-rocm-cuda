# Stage 4 trial pin - the expert-helper x pipeline-windows coexistence

Frozen copies of the binaries a stage-4 trial boots, plus the identity a window verifies BEFORE it
fires a leg.  Trial artifact: never promoted, never replaces a prod pin - promotion is the operator's
word alone.  Made by bench/ab-v0210/rpcprof/stage4_makepin.sh; regenerate by its own command line.

- engine: strata-engine = /mnt/srcds/Strata-wt-helper-ipc/build-native-906-ab3/strata, sha256 28c318602f3461a583a5aeaa1acbd01aa78d230742720743ff0dc842ef079db4, sha16 28c318602f3461a5, 50692072 B, mtime 2026-12-03 04:39:14.112924016 +0100
- helper: strata-expert-helper-patient = /mnt/srcds/Strata/v0211/build-mixed-gpu/rpcw-cuda/strata-expert-helper-patient (the LIVE prod helper: stage 4 changes engine-side
  client code only - expert_helper_socket is the engine's client, no helper-server code changed),
  sha256 2204741d231232d64752998894d6f33d998032195501212dbc608e20dd3168d1, 53399600 B
- source: helper-ipc-diet @ 321023f602
- build options: STRATA_HIP_GFX906=ON CMAKE_HIP_ARCHITECTURES=gfx906 CMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++
  CMAKE_PREFIX_PATH=/opt/rocm-6.1.0 STRATA_ENABLE_DFLASH2=ON STRATA_HAVE_DFLASH2=OFF
- runtime-env ldd (the arbiter here; a bare ldd shows /opt/rocm-6.4.4 after the reboot and is a false alarm):
  ```
libhipblas.so.2 => /opt/rocm-6.1.0/lib/libhipblas.so.2 (0x00007fa849b38000)
libamdhip64.so.6 => /opt/rocm-6.1.0/lib/libamdhip64.so.6 (0x00007fa848000000)
librocblas.so.4 => /home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4 (0x00007fa7f0400000)
  not-found count: 0
  ```
- the layout the harness boots: rpcw-hip/strata (sha-identical to strata-engine, asserted here) and
  rpcw-cuda/strata-expert-helper (sha-identical to the helper, asserted here); diag_boot.sh boots
  <pin>/rpcw-hip/strata and asserts it against WANT_SHA = 28c318602f3461a583a5aeaa1acbd01aa78d230742720743ff0dc842ef079db4
- the stage-4 gate: the coexistence engages ONLY with BOTH the expert-helper socket AND
  --pipeline-windows>=2 AND STRATA_HELPER_PIPELINE_WINDOWS=1 in the arm env.  With the env unset the
  engine refuses the combination in the same words as the last release (the generate.cpp scope
  check) and the client keeps a slot cap of 1 - the default path is byte-identical.
- per-arm boot expectations: an arm with STRATA_HELPER_PIPELINE_WINDOWS=1 and --pipeline-windows>=2
  must NOT print the exclusion refusal; an arm without the env that asks for windows>=2 MUST print
  it (the presence check); with --expert-helper-socket2 unset the armed path prints the one-channel
  advisory (a warning, not a refusal).  A refusal is a RESULT to report, never a silent pass.
- arms: the stage-4 arm set is NOT yet written - it waits on the F3 arm-set investigation (an
  MTP-draft tuple; the PIPE champion tuple cannot carry pipeline-windows).  The arm generator and
  the window configs land with that investigation's proposal.
