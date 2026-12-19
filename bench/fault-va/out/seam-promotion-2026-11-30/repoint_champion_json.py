import json, pathlib
p = pathlib.Path('/mnt/srcds/Strata/CHAMPION.json')
c = json.loads(p.read_text())
c['updated'] = '2026-11-30'
c['prod_config'] = 'prod-config-champion-20261130-seam.json'
c['engine_path'] = 'run/champion-pin-20261130-seam/rpcw-hip/strata'
c['engine_real_path'] = 'Strata-wt-helper-ipc/build-seam-only/strata (gfx906; champion source 0c6b2dde97 + the answer_room seam, ldd per machine facts)'
c['engine_sha256'] = '36c450bc24facdb09c814513ee27607f5c9e5060142b77f72129fd2737e1d22b'
c['helper_path'] = 'run/champion-pin-20261130-seam/rpcw-cuda/strata-expert-helper'
c['engine_commit'] = 'afb8a50553 (worktree helper-ipc, branch fixer/seam-only-20261130: base 0c6b2dde97, the 2026-11-29 champion source, + the seam\'s 3 hunks in src/program/generate.cpp, 25+/2-: STOP keep, live_ok-gated continuation print, READY keep)'
c['engine_note'] = ('the champion tree plus ONLY the seam. The seam changes no prefill, GEMM, KV or expert code. '
 'Isolation evidence: 8/8 cold dec144k rows clean, 565.7-575.2 tok/s, 654-865 generated, 0 #879 '
 '(bench/fault-va/out/seam-isolation-2026-11-30.md). Promotion row: cold 143865 in 251775 ms = 571.4 tok/s, '
 '718 generated, warm 21.8 s / 757, 0 #879 (bench/fault-va/out/seam-promotion-2026-11-30.md). '
 'The rejected main+seam candidate (4eac3718, main bc168f6c31) carried the #879: 1 fault in 3 cold reads.')
c['state'] = ('prod serving the 2026-11-30 seam-only tuple since 01:42 (re-booted 01:47 on an emptied conversation cache '
 'for the judged cold row). Identity from the boot lines: read_window=8, pool_bytes=34359738368, helper 3934 slots / '
 '7.32 GiB (41 MiB free of 7842), health ok, context 262144, probe ready. Sanity row dec144k thinking-off: cold '
 '571.4 tok/s / 251.8 s / 718 gen, warm 21.8 s / 757 gen, 0 faults; inside the 2026-11-29 champion band '
 '(566.7 / 253.85) and the isolation band (565.7-575.2). Caveat: the seam wrap path (STOP keep) is validated only '
 'on the forced-budget arm; the natural 144k wrap event remains unreproduced. Rollback: one boot to '
 'run/champion-pin-20261129 + prod-config-champion-20261129.json, or run/champion-pin-20261128 + its config.')
p.write_text(json.dumps(c, indent=2) + '\n')
print(json.dumps({k: c[k] for k in ('updated','prod_config','engine_path','engine_sha256','helper_path')}, indent=1))
