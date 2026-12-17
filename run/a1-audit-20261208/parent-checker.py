#!/usr/bin/env python3
"""record_name_contract_check_20261208.py - static runner/driver/gate record-name check.

ab9_driver.py writes <out>/f"{arm}-{leg}.json" (ab9_driver.py:449). This reads the runner
source, pulls the --arm/--leg the runner passes to the driver for the warm and measured
legs and the --record path it hands the gate, expands the runner's own variables with
fixture ARM values, and asserts basename(record) == f"{arm}-{leg}.json" for both legs.
Also asserts the post-leg read uses the SAME measured path the gate got, and that the
two paths are non-empty and distinct.

Pure text: no engine, no GPU, no port, no prod state.

Usage: record_name_contract_check_20261208.py <runner> [ARM...]
Exit 0 only when every arm/leg agrees; exit 1 with a CONTRACT VIOLATION line otherwise.
"""
import os
import re
import sys

src = open(sys.argv[1]).read()
arms = sys.argv[2:] or ["lent2", "lent1"]
lines = src.splitlines()
problems = []


def find_arg(lo, hi, flag):
    """Token after `flag` in lines[lo:hi], first hit; quotes stripped."""
    pat = re.compile(re.escape(flag) + r'\s+"?([^"\s]+)"?')
    for i in range(lo, min(hi, len(lines))):
        m = pat.search(lines[i])
        if m:
            return m.group(1), i
    return None, None


def expand(s, env):
    for k in sorted(env, key=len, reverse=True):
        s = s.replace("${%s}" % k, env[k]).replace("$" + k, env[k])
    return s


defs = {}
for name in ("REC", "RECW", "RECM"):
    m = re.search(r'^\s*%s="([^"]*)"' % name, src, re.M)
    if m:
        defs[name] = m.group(1)
missing = [k for k in ("REC", "RECW", "RECM") if k not in defs]
if missing:
    problems.append("runner does not derive the record path once from the driver's own "
                    "expression: missing definition(s) %s" % ", ".join(missing))

iw = next((i for i, l in enumerate(lines) if "--kind warm" in l), None)
im = next((i for i, l in enumerate(lines) if "--kind prefill" in l), None)
if iw is None or im is None:
    problems.append("cannot locate the warm (--kind warm) and measured (--kind prefill) "
                    "driver calls in the runner")
    iw, im = (iw or 0), (im or len(lines))

stop = next((i for i, l in enumerate(lines) if l.strip().startswith("stop)")), len(lines))

for arm in arms:
    env = {"ARM": arm, "KEY": "speed-%s-pp80k" % arm, "RUNDIR": "/R",
           "RUN_ID": "fixture-run", "RECORDS": "/records"}
    if not missing:
        env["REC"] = expand(defs["REC"], env)
        env["RECW"] = expand(defs["RECW"], env)
        env["RECM"] = expand(defs["RECM"], env)

    for legname, lo, hi, recvar in (("warm", iw, im, "RECW"), ("measured", im, stop, "RECM")):
        a, la = find_arg(lo, hi, "--arm")
        g, lg = find_arg(lo, hi, "--leg")
        r, lr = find_arg(lo, hi, "--record")
        if not (a and g and r):
            problems.append("arm=%s %s: cannot find --arm/--leg/--record (arm=%r leg=%r record=%r)"
                            % (arm, legname, a, g, r))
            continue
        a_e, g_e = expand(a, env), expand(g, env)
        r_e = expand(r, env)
        want = "%s-%s.json" % (a_e, g_e)
        got = os.path.basename(r_e)
        ok = want == got
        print("arm=%s %s: --arm %s --leg %s -> record %s (want basename %s: %s)"
              % (arm, legname, a_e, g_e, r_e, want, "match" if ok else "MISMATCH"))
        if not ok:
            problems.append("arm=%s %s: record basename %r != driver name %r"
                            % (arm, legname, got, want))
        if not r_e or r_e.endswith("/"):
            problems.append("arm=%s %s: empty record path %r" % (arm, legname, r_e))

    if not missing:
        f, lf = find_arg(im, stop, "[ -f")
        # find_arg strips quotes but `[ -f "$RECM" ]` has `]` after it; re-extract cleanly
        m = re.search(r'\[\s*-f\s+"?([^"\s\]]+)"?\s*\]', "\n".join(lines[im:stop]))
        post = expand(m.group(1), env) if m else None
        print("arm=%s post-leg read: %s (gate got %s)" % (arm, post, env.get("RECM")))
        if post != env.get("RECM"):
            problems.append("arm=%s: post-leg read %r is not the measured record the gate got %r"
                            % (arm, post, env.get("RECM")))
        if env.get("RECW") == env.get("RECM") or not env.get("RECW") or not env.get("RECM"):
            problems.append("arm=%s: record paths are empty or not distinct (%r vs %r)"
                            % (arm, env.get("RECW"), env.get("RECM")))

if problems:
    for p in problems:
        print("CONTRACT VIOLATION: " + p)
    print("CONTRACT FAIL: %d problem(s)" % len(problems))
    sys.exit(1)
print("CONTRACT OK: %d arm(s), warm+measured record basenames match the driver's arm-leg.json"
      % len(arms))