Seven-arm binding projections — offline review package

Status

All files are static projections only. Every sidecar and role has release=false and executed=false. No launcher, server, helper, engine, GPU, HTTP request, socket bind, process inspection, signal, network access, or production contact was performed. Qualification is not permission to run.

Inputs and exact pins

- Reviewed arm manifest: ../arm_boot_configs_20261217/SHA256SUMS, SHA-256 db801de7087f1117c111d3f44fbc9573fcfa27b3b663701ef7ce31a53c16082f.
- Frozen runner manifest: ../combined_window_runner_20261217/SHA256SUMS, SHA-256 e4c4c2b02b8a92a14cc65bfe1a60441d029cb2cc838b81492ccbe998a54797bf.
- Trial launcher: ../combined_window_runner_20261217/trial-launcher.sh, SHA-256 49182bd4a6c2b7d82fbfdf9656533f53b31a5c553ddc4c05acd773e21aa29e32.
- Trial server: ../speed_five_warm_legs_d995df88_e4863709_fresh_20261217/serve/server.py, SHA-256 beaacc55d325e6bad553b5a7442d548fab9ffb0e18f84defe491c8a067a579e5.
- Compared helper: ../candidate-pin-part3d-23c03e0ea4/rpcw-cuda/strata-expert-helper, SHA-256 bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b.
- Arm 01/02/04/05 engine: d995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2, 50,649,640 bytes.
- Arm 03/06 engine: ac44ee86435001f72658d5876a2aabde11112737b62bfe9fec2154baa1308891, 50,653,920 bytes.
- Arm 07 delivered candidate: ../wave64_serving_build_20261217/strata, SHA-256 a0fe216e61caf4acab90310a88267c16f662ffd8711dda132f238eaee8c15e35, 50,647,928 bytes.
- Arm 06 tuning table: /mnt/srcds/Strata/tuning/gfx906-down-dense-v1.txt, SHA-256 1d3a9254ed6a14b818650331a9ee7b643e030340fda2fd5d11cccd2292a52346.
- Supervisor source: tools/mixed_gpu/pair_supervisor.py, SHA-256 1ff44134e73f4006f962bad25ed344b921ec18326f84321b09741ec4db7ed7a6.

Binding shape

The six reviewed configs are projected through the existing runner socket seam only. Their saved args, control profiles and arm-specific environment values remain unchanged. The projected trial route uses loopback 127.0.0.1:8009, run/trial-spill40.sock, run/trial-spill40-2.sock, run/trial-spill40-supervisor.json and run/trial-spill40.lock. The historical production launcher is recorded as provenance only and is not used as the trial route.

Arm 07 uses the delivered Wave64 candidate as config.exe. The frozen launcher still resolves its helper and precheck from STRATA_PROD_BIN, so the projection records the exact arm-01-bin helper coordinate and d995 precheck separately. It does not create a symlink, substitute the historical 89afe169 executable, add a third executable, or change the frozen launcher. The candidate has never been executed.

Roles

- 01, 02, 04 and 05 have one static graded role each.
- 03, 06 and 07 have separate static qualification and graded roles, with fresh role-specific log and token output coordinates only.
- Qualification roles are untimed first-boot plans. They do not add requests or alter the five warm legs.
- 03 requires independent serving evidence for the ac44ee86 default down-projection build with STRATA_PREFILL_ATOMICS=not_allowed and no tuning table.
- 06 additionally requires the pinned tuning table, its digest, the same atomics value, and the separate tuned launch evidence. Verbose is absent from graded profiles.
- 07 requires the separately approved Wave64 device/parity gate and a serving qualification of the delivered a0fe216e6 candidate. Diagnostic executables and the old 89afe169 reference are not substitutes. Part 3E instrumented route/matched control is separate.

Measurement contract retained

The package retains temperature 1.0, two loop passes, helper on, both caches off, zero retries, the frozen 154,734-token prompt identity, warmup plus four warm repeats per graded arm, and memory beside speed. No speed, quality, readiness, engagement, or promotion claim is made here.

Held inputs and gates

binding_plan.json records unresolved values as holds rather than inferring them. Missing independent inputs include content hashes for model and auxiliary files, the full inherited and scrubbed environment at every boundary, exact Python/package and server import closure, resolved runtime library paths and hashes, physical device and visibility mapping, fresh qualification receipts for 03/06/07, and the approved owner/window authorization. Local Swift inventory remains parent-owned. Stale trial artifacts, production stop, socket-only restore writer exclusion, restore launch safety and one real Swift completion remain live gates. No receipt in this package clears them.

Validation

From this directory:

python3 -B -u verify_bindings.py
python3 -B -u -m unittest -v test_verify_bindings
sha256sum -c SHA256SUMS

The validator checks the reviewed manifests, exact executable/helper/server/launcher/table bytes, the existing trial socket projection, unchanged saved args and arm-specific environment, role separation, and release-disabled status. It does not start anything.
