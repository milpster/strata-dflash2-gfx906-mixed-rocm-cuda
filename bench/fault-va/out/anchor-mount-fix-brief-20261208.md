# The anchor-mount fix - fixer brief (2026-12-08, operator-ordered)

## The defect (settled, oracle-approved, both reviews landed)
DiskCache::best - include/strata/core/conversation_disk_cache.hpp:208-245 - selects the deepest
eligible prefix from {T} u ckpt_prefixes under p < n and p <= shared, and ITS OWN COMMENT (lines
204-206) says the lookup never consults the anchor/pair_prefix scalars. So the gen-end anchors
(142 captured in the measured region, advertised per generation as e.g. "anchor=13007
pair=13007" in the park lines) are invisible to mount selection: the floors land on the
prompt_cache_every = 16384 lattice (generate.cpp:1088 via pp_next_check :20011 and
periodic_checkpoint :15523), and off_path (:19793-19799, c.ids.size() > resume) erases
checkpoints past the mount so the next turn re-pins. Result (oracle-settled): 141 of 142
captured anchors were never selected; a switch-back re-mounts at the old 16,384 lattice and
re-reads the tail above it (observed up to ~18k tokens, ~35 s at ~513 tok/s).

## The fix (the operator's words: "do the 60k intervals and the fixes you proposed too")
Make best() see the gen-end anchors: include the anchor T (and its pair prefix) in the candidate
set, or consult the anchor/pair_prefix scalars during selection. Requirements:
- The anchor carries a restore PAIR (target+draft); the W2 parity record proved pair-restore
  mounts work. Respect the lookup's existing rules: full = p >= n refusal, p <= shared, and the
  pair-mount mechanics exactly as the checkpoint mounts use them.
- Select the NEWEST PUBLISHED anchor (staleness is correct by design: the prod config moves to
  park-gain 60000, so anchors publish at ~60k advance - the fix must not assume fresh anchors).
- Conversations WITHOUT anchors must keep the exact current selection path (no regression on
  the non-anchored population; the sub-16k and no-pair cases behave as today).
- Surgical: no changes to capture, to the park path, or to the pair bookkeeping.

## Constraints (box rules)
- Work in /mnt/srcds/Strata-wt-helper-ipc on helper-ipc-diet; commit incrementally; NEVER push
  (the parent pushes).
- BUILD-ONLY: no boots, no GPU work, nothing on port 8009.
- Canonical gfx906 configure: PATH=/opt/rocm-6.1.0/bin:$PATH cmake -S . -B build-906 -G Ninja
  -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906
  -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++
  -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0 -DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF
  (ROCm 6.1.0 userspace ONLY, never /opt/rocm 7.x; the box's CMAKE_HIP_FLAGS needs
  --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15).
- Verify ldd under LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib
  (hipblas.so.2 + amdhip64.so.6 -> /opt/rocm-6.1.0/lib, rocblas.so.4 ->
  /home/srcds/rocm-gfx906-xnack/lib); record the sha256 of the built binary.
- Search for existing conversation-cache tests and run them if they exist without a GPU.
- Report: the commit ids, the diff summary, the test results, the binary sha256 - the parent
  then sends the work to the oracle for review before anything boots.
