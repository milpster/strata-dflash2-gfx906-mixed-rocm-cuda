import hashlib, difflib, io

W = "/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/"
R = W + "run_warm_temp0_ladder.boundary_candidate.py"
T = W + "test_window_runner_transient_retry.py"

RUNNER_PRE = "a0f15be9563450986845351172012f378abf43f40f20455004ee6376e028b2d4"
TEST_PRE = "bfe5a9b77a3e21639383b9c9500bf20cc64b3010d258d5e1e7eb0fcb757d8335"

def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()

r = open(R).read()
t = open(T).read()

mark = "\n# THE END-OF-SEQUENCE SET THE FROZEN ENGINE"
i1 = r.index(mark)
g1 = 'DRAFT_POSITIVE_GATES = ("drafts_offered_gt0", "drafts_accepted_gt0")'
i2 = r.index(g1, i1)
i2 = r.index("\n", i2) + 1
r = r[:i1] + "\n" + r[i2:]

s = r.index("    return g\n\n\ndef early_natural_eos_proof")
tail = "    return proof\n\n\n"
e = r.index(tail, s) + len(tail)
r = r[:s] + "    return g\n\n\n" + r[e:]

nb = "                #\n                # ONE WAIVER, AND IT IS SPENT HERE"
b = r.index(nb)
z = r.index('                if verdict["evidence_missing_legs"]:', b)
old_anchor = ('                bad_evidence = [f"{leg}:{k}" for leg, gates in verdict["evidence"].items()\n'
              '                                for k, ok in gates.items() if not ok]\n')
r = r[:b] + old_anchor + r[z:]

bm = "# =====================================================================\n# THE EARLY-NATURAL-EOS WAIVER"
tb = t.index(bm)
tz = t.index('for d in W.glob("scratch_retry_*"):', tb)
t = t[:tb] + t[tz:]

out = []
out.append("runner reconstructed : " + sha(r))
out.append("runner expected      : " + RUNNER_PRE)
out.append("runner MATCH         : " + str(sha(r) == RUNNER_PRE))
out.append("test reconstructed   : " + sha(t))
out.append("test expected        : " + TEST_PRE)
out.append("test MATCH           : " + str(sha(t) == TEST_PRE))

if sha(r) == RUNNER_PRE and sha(t) == TEST_PRE:
    now_r = open(R).read()
    now_t = open(T).read()
    d1 = list(difflib.unified_diff(r.splitlines(), now_r.splitlines(), "pre/runner", "now/runner", n=3, lineterm=""))
    d2 = list(difflib.unified_diff(t.splitlines(), now_t.splitlines(), "pre/test", "now/test", n=3, lineterm=""))
    def stat(d):
        return (sum(1 for l in d if l.startswith("@@")),
                sum(1 for l in d if l.startswith("+") and not l.startswith("+++")),
                sum(1 for l in d if l.startswith("-") and not l.startswith("---")))
    out.append("runner hunks/added/removed : %d / %d / %d" % stat(d1))
    out.append("test   hunks/added/removed : %d / %d / %d" % stat(d2))
    open(W + "scoped_diff_early_eos.patch", "w").write("\n".join(d1 + d2) + "\n")
    out.append("patch written: scoped_diff_early_eos.patch")
else:
    out.append("REFUSED to emit a diff: preimage reconstruction did not reproduce the recorded bytes")

print("\n".join(out))
