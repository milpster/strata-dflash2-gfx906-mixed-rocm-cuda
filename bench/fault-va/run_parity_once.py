#!/usr/bin/env python3
"""Run the temp-0 parity check once, reusing the window harness's proven stop/boot.
Stop prod, run parity_two_binaries_temp0.sh control vs champion, restore the normal boot.
Always restores, even when parity fails."""
import json, subprocess, sys, time
from pathlib import Path

HARNESS_DIR = Path('/mnt/srcds/Strata-wt-convwindow/bench/conv-cache-window')
sys.path.insert(0, str(HARNESS_DIR))
import run_phase0_window as rw

PARITY = Path('/mnt/srcds/Strata/bench/fault-va/parity_two_binaries_temp0.sh')
CONTROL = Path('/mnt/srcds/Strata-wt-repro-f237/build-control/strata')
CHAMPION = Path('/mnt/srcds/Strata/run/candidate-pin-20261209-anchorfix-k1/rpcw-hip/strata')
PACK = Path('/mnt/srcds/ai/iq3xxs-ud')
TOKENS = Path('/mnt/srcds/Strata/bench/fault-va/out/parity-tokens-ids.txt')

def main() -> int:
    out = Path('/mnt/srcds/Strata/bench/fault-va/out/parity-once-' + time.strftime('%Y%m%d-%H%M%S'))
    out.mkdir(parents=True, exist_ok=True)
    rb = rw.Runbook(execute=True, out=out)
    rb.say('parity run: control vs champion, temp 0')
    for name, p in (('control', CONTROL), ('champion', CHAMPION)):
        rb.say('  %-8s %s' % (name, p))
    parity_rc = None
    restore_error = None
    try:
        rb.stop_pair()
        SHARDS = ['/mnt/srcds/ai/Qwen3.8-Flash-Next-UD-IQ3_XXS-0000%d-of-00004.gguf' % i for i in (1, 2, 3, 4)]
        ple = '/mnt/srcds/ai/Qwen3.8-Flash-Next-PLE-Q8_0.gguf'
        argv = [str(PARITY), '--a', str(CONTROL), '--b', str(CHAMPION),
                '--pack', str(PACK), '--tokens-file', str(TOKENS),
                '--max-new', '64', '--gpu', '0,1', '--out', str(out / 'parity'),
                '--native', SHARDS[0], '--ple-gguf', ple, '--spec', '5', '--prefill', '16384',
                '--expert-profile', '/mnt/srcds/Strata/data/expert-profile.bin', '--expert-cache', 'auto']
        for sh in SHARDS:
            argv += ['--native-dense-gguf', sh]
        rb.say('[parity] $ ' + ' '.join(argv))
        p = subprocess.run(argv, capture_output=True, text=True, timeout=2400)
        parity_rc = p.returncode
        rb.say('[parity] rc=%d' % p.returncode)
        if p.stdout.strip(): rb.say('[parity] stdout: ' + p.stdout.strip()[-2000:])
        if p.stderr.strip(): rb.say('[parity] stderr: ' + p.stderr.strip()[-2000:])
    finally:
        try:
            log_start = rb.boot(False)
            rb.verify_normal_boot(log_start)
            rb.say('[restore] OK')
        except Exception as e:
            restore_error = e
            rb.say('[restore] FAILED: %r' % (e,))
    summary = {'parity_rc': parity_rc, 'out': str(out),
               'restore_ok': restore_error is None}
    pt = out / 'parity' / 'parity.txt'
    if pt.exists():
        summary['parity_txt'] = pt.read_text().strip()
    (out / 'summary.json').write_text(json.dumps(summary, indent=1) + chr(10))
    rb.say('SUMMARY ' + json.dumps(summary))
    if restore_error is not None:
        return 5
    return 0 if parity_rc == 0 else (parity_rc or 1)

if __name__ == '__main__':
    sys.exit(main())