# stage1-measure-pin-20261202

Stage-1 MEASURE trial pin. Engine: /mnt/srcds/Strata-wt-helper-ipc/build-906-stage1/strata
(branch helper-ipc-diet, commits e61229cad9 + 1ea522bce0 + 72094c94ca; fresh machine-facts
configure, sha16 b2569a319597e; runtime-env ldd identity verified: libhipblas.so.2 +
libamdhip64.so.6 -> /opt/rocm-6.1.0/lib, librocblas.so.4 -> /home/srcds/rocm-gfx906-xnack/lib).
Helper: copied VERBATIM from run/candidate-pin-20261201-upstream-ports/rpcw-cuda (the champion
helper — stage 1 changes no helper code; 1d rides STRATA_RPC_PROFILE on this same binary).
Build identity rule post-reboot: bare ldd does not arbitrate; runtime-env ldd + /proc maps do.
See bench/fault-va/out/helper-stage1-measure-implementation-2026-12-01.md.
