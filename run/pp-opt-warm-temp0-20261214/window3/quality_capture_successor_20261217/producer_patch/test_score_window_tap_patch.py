"""Offline checks of the actual patch postimage; no subprocess, C++ build or device work."""
from dataclasses import dataclass
from pathlib import Path
import re
import unittest

HERE = Path(__file__).resolve().parent
BASE = Path('/mnt/srcds/Strata-wt-stack-s123-r2')
HEADER = 'include/strata/core/score_window_tap.hpp'
VERIFY = 'src/core/verify.cpp'
GEN = 'src/program/generate.cpp'
REMOTE = 'src/core/remote_experts.cpp'
SOCKET = 'src/core/expert_helper_socket.cpp'
GUARD = '#if defined(STRATA_BUILD_SCORE_WINDOW_TAP) && STRATA_BUILD_SCORE_WINDOW_TAP'


def postimages():
    patch = (HERE / 'score_window_tap_successor.patch').read_text().splitlines(keepends=True)
    names = [i for i, line in enumerate(patch) if line.startswith('diff --git ')] + [len(patch)]
    result = {}
    for i, end in zip(names, names[1:]):
        name = patch[i].split()[3].removeprefix('b/')
        original = [] if name == HEADER else (BASE / name).read_text().splitlines(keepends=True)
        hunks = [j for j in range(i+1,end) if patch[j].startswith('@@ ')] + [end]
        out, at = [], 0
        for first, last in zip(hunks,hunks[1:]):
            old, nold, new, nnew = map(int, re.fullmatch(r'@@ -(\d+),(\d+) \+(\d+),(\d+) @@\n', patch[first]).groups())
            start = max(0,old-1)
            assert start >= at
            out.extend(original[at:start]); at = start
            assert len(out) == new-1
            added, consumed = 0, 0
            for line in patch[first+1:last]:
                if line[0] in ' -':
                    assert original[at] == line[1:], (name, at+1, line)
                    at += 1; consumed += 1
                if line[0] in ' +':
                    out.append(line[1:]); added += 1
            assert (consumed,added) == (nold,nnew)
        result[name] = ''.join(out + original[at:])
    return result


def function(text, signature):
    at = text.index(signature)
    match = re.search(r'(?m)^([ ]*)[^\n]*' + re.escape(signature), text[:at+len(signature)])
    depth = len(match[1])
    end = re.search(r'(?m)^' + ' '*depth + r'}(?:;)?[ \t]*$', text[at:])
    assert end, signature
    return text[at:at+end.end()]


def in_order(test, text, *markers):
    start = 0
    for marker in markers:
        at = text.find(marker,start)
        test.assertGreaterEqual(at,0,marker)
        start = at + len(marker)


def off(text):
    depth = 0
    keep = False
    out = []
    for line in text.splitlines(keepends=True):
        cmd = line.strip()
        directive = re.match(r'#\s*(if|ifdef|ifndef|else|endif)\b',cmd)
        key = directive.group(1) if directive else ''
        if depth == 0:
            if cmd == GUARD:
                depth, keep = 1, False
            else:
                out.append(line)
            continue
        if key in ('if', 'ifdef', 'ifndef'):
            depth += 1
        elif key == 'else' and depth == 1:
            keep = True
            continue
        elif key == 'endif':
            depth -= 1
            if depth == 0:
                continue
        if keep:
            out.append(line)
    assert depth == 0
    return ''.join(out)


def evaluate(expr, **values):
    """Only check simple boolean predicates copied from the trusted patch file."""
    expr = re.sub(r'\b(\w+)\.size\(\)', r'len(\1)', expr)
    expr = re.sub(r'\btrue\b', 'True', expr)
    expr = re.sub(r'\bfalse\b', 'False', expr)
    expr = re.sub(r'!(?!=)', ' not ', expr)
    expr = expr.replace('&&',' and ').replace('||',' or ')
    return eval(' '.join(expr.split()), {'__builtins__': {}, 'len': len}, values)


@dataclass
class Begin:
    token: int
    rows: list


class ProducerPatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = postimages()
        cls.tap = cls.src[HEADER]

    def body(self, signature):
        return function(self.tap,signature)

    def test_post_commit_only_publication(self):
        in_order(self,self.src[GEN],'tap->start_window(q,T)','Tap::Execution execution(tap)',
                 'nonfinite_hit(ver, "prompt")','tap->tsv.f','!ver.commit(T, e)',
                 'if (tp == nullptr || !df2.context(tp, T, q, e)) return false;',
                 'context_done = true','tap->finish_window()')
        in_order(self,self.body('void finish_window()'),'window->context_done','window->stages.size() == 2',
                 'if (pending.empty()) publish(std::move(window))','else deferred =')
        in_order(self,self.body('void commit_complete('),'"unassigned stage commit completion"','c.complete = stamp()',
                 'output("commit"','pending.erase(it)','if (deferred && pending.empty()) publish')
        publish = self.body('void publish(')
        in_order(self,publish,'ready->context_done && pending.empty()','w.score.done = stamp()',
                 'receipts.write(line)','receipts.flush()')
        self.assertEqual(self.tap.count('receipts.write('),1)

    def test_both_cpu_served_busy_branches_are_not_zero(self):
        proxy = function(self.src[REMOTE], 'bool RemoteExperts::proxy_begin(')
        in_order(self,proxy,'score_window_tap::pre_begin,claims,0,false','if (claims.empty()) return true',
                 'helper_->begin_q8k','kErrBusy','score_window_tap::q8k,claims,0,true','claims.clear();','return true;',
                 'helper_->begin(','kErrBusy','score_window_tap::q8_1,claims,0,true','claims.clear();','return true;')
        expression = re.search(r'return branch == (\w+) \? (\w+) : (\w+);', self.body('inline Outcome begin_outcome')).groups()
        cond, yes, no = expression
        self.assertEqual([yes if b == cond else no for b in ('q8k','q8_1')], ['busy_q8k','busy_q8_1'])
        self.assertIn('return count == 0 ? zero_claim : unresolved;',self.body('inline Outcome begin_outcome'))

    def test_mismatched_return_count_is_not_credited(self):
        expr = re.search(r'return ([^;]+);',self.body('inline bool matched_rows')).group(1)
        for token, rows, count, expected in ((7,[1,4],2,True),(7,[1],2,False),(7,[4,1],2,False),(0,[1,4],2,False)):
            self.assertEqual(evaluate(expr,token=token,rows=rows,count=count,begin=Begin(7,[1,4])),expected)
        in_order(self,self.body('void validated('),'count > 0','(size_t)count == rows.size()', 'matched_rows(',
                 'refuse("helper returned count','a.finish =')
        in_order(self,self.src[SOCKET],'window_reply_take(slot','validate_rows_payload(data, size','score_tap->validated(')

    def test_done_does_not_credit_a_segment(self):
        ready = self.body('bool request_ready()')
        expr = re.search(r'return (it != segment_rows\.end\(\) && it->second > 0);',ready).group(1)
        self.assertTrue(expr)
        expr = expr.replace('it != segment_rows.end()', 'found').replace('it->second','rows')
        self.assertFalse(evaluate(expr,found=False,rows=0))
        self.assertFalse(evaluate(expr,found=True,rows=0))
        self.assertTrue(evaluate(expr,found=True,rows=1))
        terminal = self.body('void terminal(')
        in_order(self,terminal,'request_ready()','std::fflush(stdout)','output("terminal"')
        self.assertNotIn('segment_rows[',terminal)

    def test_correct_tuples_wrong_final_runs(self):
        ordered = self.body('inline bool ordered_visits')
        predicates = re.findall(r'if \((got\[i\].capture.plan.[^\n]+)\) return false;',ordered)
        self.assertEqual(len(predicates),2)
        from types import SimpleNamespace as NS
        tuples = [(0,0,30,0,0),(1,30,48,1,0),(0,0,30,2,1),(1,30,48,3,1)]
        runs = [[(0,30,0)],[(30,32,0)],[(16,30,1)],[(30,32,1),(32,48,0)]]
        pinned = [NS(tuple=t,runs=r,stage=t[0]) for t,r in zip(tuples,runs)]
        got = [NS(capture=NS(plan=NS(**vars(p)))) for p in pinned]
        def differences():
            return [[evaluate(e,got=got,pinned=pinned,i=i) for i in range(4)] for e in predicates]
        self.assertEqual(differences(),[[False]*4,[False]*4])
        got[-1].capture.plan.runs = list(reversed(runs[-1]))
        self.assertEqual(differences(),[[False]*4,[False,False,False,True]])

    def test_post_flush_commit_failure_has_no_receipt(self):
        window = self.src[GEN].split('auto read_windows =',1)[1].split('auto refill_issue =',1)[0]
        in_order(self,window,'tap->tsv.f','if (!ver.commit(T, e)','return false;', 'tap->finish_window()')
        in_order(self,self.body('void checked_score('),'tsv.write(bytes); tsv.flush();','window->score =')
        commit = function(self.src[VERIFY], 'bool Verifier::commit(')
        in_order(self,commit,'cudaGraphLaunch(commit_exec_', 'if (le != cudaSuccess)',
                 'cudaStreamSynchronize(cs_)','if (se != cudaSuccess)','t->commit_submit')
        in_order(self,self.src[GEN],'bool sp_ok = read_to <= at','if (tap && !sp_ok) score_tap::refuse','if (!sp_ok && win && nf_hit')

    def test_scored_prelaunch_refuses_before_launch(self):
        check = re.search(r'need\(([^,]+),',self.body('inline void assert_serial')).group(1)
        for pre, overlap, allowed in ((False,False,True),(True,False,False),(False,True,False),(True,True,False)):
            self.assertEqual(evaluate(check,prelaunch=pre,overlap=overlap),allowed)
        for name in ('prelaunch','pl_launch'):
            code = function(self.src[VERIFY],f'bool Verifier::{name}(')
            in_order(self,code,'assert_serial(true,false)','cudaGraphLaunch(')
        in_order(self,self.src[VERIFY],'const bool pre = prelaunched_ == T;','assert_serial(pre || prelaunched_ != 0,chain_overlap())','tap->submit' if 'tap->submit' in self.src[VERIFY] else 'tap_exec = bank(T)')

    def test_compiled_off_source_reconstruction_not_preprocessor_proof(self):
        for path, text in self.src.items():
            if path != HEADER:
                self.assertEqual(off(text),(BASE/path).read_text(),path)

    def test_bootstrap_is_refused_without_creating_tap(self):
        self.assertIn('return false;',self.body('inline bool obtain_reviewed_bootstrap('))
        in_order(self,self.body('inline void start()'),'if (!value || std::strcmp(value,"0") == 0) return;',
                 '"unsupported runtime switch"','"BOOTSTRAP_ADDENDUM_REQUIRED"','new Tap')

    def test_hook_event_set_no_stdout_receipts_and_checked_final(self):
        self.assertEqual(set(re.findall(r'output\("([a-z_]+)"',self.tap)),
                         {'capture_create','capture_retire','commit','warmup_score','terminal','engine_final'})
        self.assertNotIn('"SCORE_WINDOW "',self.src[GEN])
        in_order(self,self.body('void finish()'),'!deferred && pending.empty()','tsv.close(); receipts.close()',
                 'output("engine_final"','::close(boot.pipe)')


if __name__ == '__main__':
    unittest.main(verbosity=2)