#!/usr/bin/env python3
"""record_name_contract_check_20261208.py - static runner/driver/gate record-name check.

ab9_driver.py writes <out>/f"{arm}-{leg}.json" (ab9_driver.py:449). This reads the runner
source, pulls the --arm/--leg the runner passes to the driver for the warm and measured
legs and the --record path it hands the gate, expands the runner's own variables with
fixture ARM values, and asserts basename(record) == f"{arm}-{leg}.json" for both legs.
Also asserts the post-leg read uses the SAME measured path the gate got, that the two
paths are non-empty and distinct, that the pre-existence refusal loop uses those same two
variables (and no "$RUNDIR/$KEY" path is built anywhere), and that --out is the same
directory the records land in.

With --driver it also checks the other half of the contract: the driver's own
leg_record() -f expression must build the SAME basename the runner's --arm/--leg produce.
That is the pair that broke on 2026-12-09 (runner fixed, reader stale).

Pure text: no engine, no GPU, no port, no prod state.

Usage: record_name_contract_check_20261208.py <runner> [--driver PATH] [ARM...]
Exit 0 only when every arm/leg agrees; exit 1 with CONTRACT VIOLATION lines otherwise.
"""
import os
import re
import sys

argv = sys.argv[1:]
if not argv:
    print("usage: record_name_contract_check_20261208.py <runner> [--driver PATH] [ARM...]")
    sys.exit(2)
runner_path = argv[0]
driver_path = None
arms = []
i = 1
while i < len(argv):
    if argv[i] == "--driver" and i + 1 < len(argv):
        driver_path = argv[i + 1]
        i += 2
        continue
    arms.append(argv[i])
    i += 1
arms = arms or ["lent2", "lent1"]

src = open(runner_path).read()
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

mk = re.search(r'^\s*KEY="([^"]*)"', src, re.M)
if not mk:
    problems.append("runner does not define KEY= (cannot tie the leg name to the record)")
    key_expr = "speed-$ARM-pp80k"
else:
    key_expr = mk.group(1)

iw = next((i for i, l in enumerate(lines) if "--kind warm" in l), None)
im = next((i for i, l in enumerate(lines) if "--kind prefill" in l), None)
if iw is None or im is None:
    problems.append("cannot locate the warm (--kind warm) and measured (--kind prefill) "
                    "driver calls in the runner")
    iw, im = (iw or 0), (im or len(lines))

stop = next((i for i, l in enumerate(lines) if l.strip().startswith("stop)")), len(lines))

for arm in arms:
    env = {"ARM": arm, "KEY": expand(key_expr, {"ARM": arm}), "RUNDIR": "/R",
           "RUN_ID": "fixture-run", "RECORDS": "/records"}
    if not missing:
        env["REC"] = expand(defs["REC"], env)
        env["RECW"] = expand(defs["RECW"], env)
        env["RECM"] = expand(defs["RECM"], env)

    for legname, lo, hi, recvar in (("warm", iw, im, "RECW"), ("measured", im, stop, "RECM")):
        a, la = find_arg(lo, hi, "--arm")
        g, lg = find_arg(lo, hi, "--leg")
        r, lr = find_arg(lo, hi, "--record")
        o, lo_ = find_arg(lo, hi, "--out")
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
        if o:
            o_e = os.path.normpath(expand(o, env))
            r_dir = os.path.dirname(os.path.normpath(r_e))
            if o_e != r_dir:
                problems.append("arm=%s %s: --out %r is not the record directory %r"
                                % (arm, legname, o_e, r_dir))
        else:
            problems.append("arm=%s %s: no --out on the driver call" % (arm, legname))

    if not missing:
        m = re.search(r'\[\s*-f\s+"?([^"\s\]]+)"?\s*\]', "\n".join(lines[im:stop]))
        post = expand(m.group(1), env) if m else None
        print("arm=%s post-leg read: %s (gate got %s)" % (arm, post, env.get("RECM")))
        if post != env.get("RECM"):
            problems.append("arm=%s: post-leg read %r is not the measured record the gate got %r"
                            % (arm, post, env.get("RECM")))
        if env.get("RECW") == env.get("RECM") or not env.get("RECW") or not env.get("RECM"):
            problems.append("arm=%s: record paths are empty or not distinct (%r vs %r)"
                            % (arm, env.get("RECW"), env.get("RECM")))

    if not missing:
        loop = next((l for l in lines if re.match(r'^\s*for t in ', l)), None)
        if not loop or "$RECW" not in loop or "$RECM" not in loop:
            problems.append("arm=%s: the pre-existence refusal loop does not use $RECW/$RECM "
                            "(got %r)" % (arm, (loop or "").strip()))
        for n, l in enumerate(lines, 1):
            if l.lstrip().startswith("#"):
                continue
            if re.search(r'\$\{?RUNDIR\}?/\$\{?KEY', l):
                problems.append("runner:%d still builds a $RUNDIR/$KEY path: %s"
                                % (n, l.strip()))

if driver_path:
    dsrc = open(driver_path).read()
    dlines = dsrc.splitlines()
    start = next((i for i, l in enumerate(dlines) if l.startswith("leg_record()")), None)
    if start is None:
        problems.append("driver has no leg_record() at line start")
    else:
        end = next((i for i in range(start + 1, len(dlines)) if dlines[i].rstrip() == "}"),
                   len(dlines))
        body = "\n".join(dlines[start:end])
        m = re.search(r'\[\s*-f\s+"?([^"\s\]]+)"?\s*\]', body)
        if not m:
            problems.append("driver leg_record has no [ -f ... ] record test")
        else:
            token = m.group(1)
            for arm in arms:
                got = os.path.basename(expand(token, {"RECROOT": "/records",
                                                      "rid": "fixture-run",
                                                      "1": arm, "arm": arm}))
                env = {"ARM": arm, "KEY": expand(key_expr, {"ARM": arm})}
                a = "speed-%s" % arm
                g = expand(key_expr, env)
                want = "%s-%s.json" % (a, g)
                ok = got == want
                print("driver leg_record arm=%s: %s (want %s: %s)"
                      % (arm, got, want, "match" if ok else "MISMATCH"))
                if not ok:
                    problems.append("driver leg_record reads %r but the runner writes %r"
                                    % (got, want))

if problems:
    for p in problems:
        print("CONTRACT VIOLATION: " + p)
    print("CONTRACT FAIL: %d problem(s)" % len(problems))
    sys.exit(1)
print("CONTRACT OK: %d arm(s), runner record names, refusal loop, --out, post-leg read%s"
      % (len(arms), " and driver leg_record all agree" if driver_path else " agree"))