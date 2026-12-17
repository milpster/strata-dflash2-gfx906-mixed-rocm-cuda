import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import part3d_evidence as gate
import run_part3d_tuned_table_window as runner

HERE = Path(__file__).resolve().parent
TABLE = runner.TUNING_TABLE
EXE = Path('/staged/rpcw-hip/strata')
PROC = {'pid': 11, 'stat_start_ticks': 22, 'sha256': gate.ENGINE_SHA, 'exe': str(EXE)}
START = f'[strata] 2026-12-17 12:00:00 engine started: {EXE} --serve --spec 5\n'
GOOD_PICK = 'prefill gemm: rocBLAS solution 605556491 for T=192 N=2560 K=640 ldy=2560\n'
GOOD_SUMMARY = 'prefill gemm: rocBLAS tuning summary tuned_launches=12 fallbacks=0\n'
DEFAULT = 'prefill gemm: rocBLAS default kernel; no row for T=4096 N=2560 K=640 ldy=2560\n'
REFUSAL = 'prefill gemm: rocBLAS solution 605556491 refused (status 7) for T=192 N=2560 K=640 ldy=2560; the default kernel this time\n'


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / 'engine.log'
        _, rows, tuned = gate.read_table(TABLE)
        self.load = f'prefill gemm: rocBLAS tuning enabled ({rows} rows, {tuned} with a solution, {gate.ARCH}, rocBLAS {gate.VERSION})\n'
        self.identity = {'engine': PROC, 'env': {'STRATA_ROCBLAS_TUNING': str(TABLE),
                                               'STRATA_ROCBLAS_VERBOSE': '1',
                                               'STRATA_PREFILL_ATOMICS': 'not_allowed'}}

    def fixture(self, pick=GOOD_PICK, prefix=None, suffix='', load=None):
        if prefix is None:
            prefix = START + gate.PIN + '\n' + (self.load if load is None else load)
        payloads = [pick + DEFAULT + 'serve 0\n', 'serve 1\n', 'serve 2\n']
        records = []
        cursor = len(prefix.encode())
        for name, body in zip(runner.LEG_NAMES, payloads):
            end = cursor + len(body.encode())
            records.append({'leg': name, 'valid': True, 'proc_before': PROC, 'proc_after': PROC,
                            'log_offsets': [cursor, end]})
            cursor = end
        self.log.write_bytes((prefix + ''.join(payloads) + suffix).encode())
        st = self.log.stat()
        return (st.st_dev, st.st_ino), records

    def begin(self, inode, records, last_proc=PROC, identity=None):
        return gate.begin(TABLE, self.log, inode, identity or self.identity, records, last_proc,
                          runner.LEG_NAMES, EXE)

    def finish(self, inode, cap, shutdown=GOOD_SUMMARY, rc=0):
        with self.log.open('ab') as f:
            f.write(shutdown.encode())
        return gate.finish(self.log, inode, cap, rc, EXE)

    def test_positive_tie_and_intentional_default(self):
        inode, rec = self.fixture()
        proof = self.finish(inode, self.begin(inode, rec))
        self.assertEqual(proof['down_picks'], [{'leg': 'warmup', 'T': 192, 'bucket': 128, 'solution': 605556491}])
        self.assertEqual((proof['tuned_launches'], proof['fallbacks']), (12, 0))

    def test_invalid_evidence(self):
        prefix = START + gate.PIN + '\n' + self.load
        cases = [
            ('wrong shape', {'pick': GOOD_PICK.replace('K=640', 'K=6144')}, GOOD_SUMMARY, 0, 'no exact down'),
            ('wrong id on tie', {'pick': GOOD_PICK.replace('605556491','605556486')}, GOOD_SUMMARY, 0, 'nearest'),
            ('nearest default', {'pick': GOOD_PICK.replace('T=192', 'T=4096')}, GOOD_SUMMARY, 0, 'nearest'),
            ('no picks', {'pick': ''}, GOOD_SUMMARY, 0, 'no exact down'),
            ('boot only pick', {'pick': '', 'prefix': prefix + GOOD_PICK}, GOOD_SUMMARY, 0, 'no exact down'),
            ('late load', {'prefix': START, 'pick': GOOD_PICK + gate.PIN + '\n' + self.load}, GOOD_SUMMARY, 0, 'does not precede'),
            ('wrong arch', {'load': self.load.replace('gfx906', 'gfx1030')}, GOOD_SUMMARY, 0, 'load identity'),
            ('short version', {'load': self.load.replace(gate.VERSION, '4.1.0')}, GOOD_SUMMARY, 0, 'load identity'),
            ('missing pin', {'prefix': START + self.load}, GOOD_SUMMARY, 0, 'handle pin'),
            ('refusal', {'suffix': REFUSAL}, GOOD_SUMMARY, 0, 'refusal'),
            ('failed stop', {}, GOOD_SUMMARY, 1, 'stop did not'),
            ('no shutdown summary', {}, 'teardown\n', 0, 'fresh shutdown summary'),
            ('zero launches', {}, GOOD_SUMMARY.replace('=12', '=0'), 0, 'counters'),
            ('fallbacks', {}, GOOD_SUMMARY.replace('fallbacks=0', 'fallbacks=1'), 0, 'counters'),
            ('pre-stop summary', {'suffix': GOOD_SUMMARY}, GOOD_SUMMARY, 0, 'pre-stop summary'),
            ('two summaries for one handle', {}, GOOD_SUMMARY * 2, 0, 'ambiguous'),
            ('restart', {}, START + GOOD_SUMMARY, 0, 'exactly one start'),
        ]
        for name, kw, summary, rc, message in cases:
            with self.subTest(name=name), self.assertRaisesRegex(gate.EvidenceError, message):
                inode, rec = self.fixture(**kw)
                self.finish(inode, self.begin(inode, rec), summary, rc)

    def test_binding(self):
        inode, rec = self.fixture()
        with self.assertRaisesRegex(gate.EvidenceError, 'identity changed'):
            self.begin(inode, rec, dict(PROC, stat_start_ticks=23))
        with self.assertRaisesRegex(gate.EvidenceError, 'leg process'):
            changed = [dict(rec[0], proc_after=dict(PROC, pid=12)), *rec[1:]]
            self.begin(inode, changed)
        with self.assertRaisesRegex(gate.EvidenceError, 'env proof'):
            self.begin(inode, rec, identity=dict(self.identity, env={}))
        cap = self.begin(inode, rec)
        self.log.rename(self.root / 'old.log')
        self.log.write_bytes(cap[1])
        with self.assertRaisesRegex(gate.EvidenceError, 'same-log'):
            self.finish(inode, cap)

    def test_table_digest(self):
        altered = self.root / 'table.txt'
        altered.write_bytes(TABLE.read_bytes() + b'\n')
        with self.assertRaisesRegex(gate.EvidenceError, 'digest mismatch'):
            gate.read_table(altered)

    def test_runner_keeps_correctness_and_restore_separate(self):
        for token_pass, shutdown, expected in ((True, GOOD_SUMMARY, 'pass'),
                                                (False, GOOD_SUMMARY, 'completed_mismatch'),
                                                (True, '', 'lost')):
            with self.subTest(token_pass=token_pass, expected=expected), contextlib.ExitStack() as stack:
                inode, rec = self.fixture()
                adir = self.root / expected
                events = []
                def stop():
                    events.append('stop')
                    with (adir / 'logs/engine.log').open('ab') as f:
                        f.write(shutdown.encode())
                    return 0
                def boot(adir, variant):
                    target = adir / 'logs/engine.log'
                    target.write_bytes(self.log.read_bytes())
                    st = target.stat()
                    return dict(self.identity, pin_scan={}, evidence_log_inode=(st.st_dev, st.st_ino))
                def legs(adir):
                    events.append('legs')
                    return rec
                verdict = {'repeat_gate_repeat1_vs_repeat2': {'pass': token_pass},
                           'one_engine_process_all_legs': {'pass': True},
                           'evidence': {}, 'evidence_missing_legs': []}
                for name, mock in {'OUT': self.root, 'ENGINE': EXE, 'variant_config': lambda *a: {},
                                   'stop_requested': lambda: False, 'attempt_dir': lambda *a: adir,
                                   'boot': boot, 'run_legs': legs, 'judge': lambda *a: verdict,
                                   'pin_scan': lambda *a: {}, 'pin_evidence_gates': lambda *a: {},
                                   'engine_pid': lambda: 11, 'proc_sha_and_ticks': lambda *_: PROC,
                                   'stop_stack': stop, 'restore': lambda: events.append('restore'),
                                   'gpu_error_lines': lambda *_: []}.items():
                    stack.enter_context(patch.object(runner, name, mock))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                runner.run_ladder(type('Args', (), {'lost_reruns': 0})())
                import json
                result = json.loads((self.root / 'ladder_verdict.json').read_text())['variants'][0]
                self.assertEqual(result['status'], expected)
                self.assertEqual(result['attempts'][0]['correctness_status'], 'pass' if token_pass else 'completed_mismatch')
                if not shutdown:
                    self.assertEqual(result['attempts'][0]['status'], 'invalid_evidence')
                self.assertEqual(events, ['legs', 'stop', 'restore'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
