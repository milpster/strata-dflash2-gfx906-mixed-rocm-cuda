# check_build_freshness.py - detect stale object files (header-skew / ODR misbuilds).

# A .o compiled against an OLD header, linked together with .o files built against the NEW
# header, gives one binary two layouts for the same struct or two bodies for the same inline
# function. It corrupts the heap at a fixed point at startup, and glibc reports it as
# "free(): double free detected in tcache 2" even though no source line frees anything twice.
# Ninja normally prevents this; a cache hit or an interrupted configure does not.
#
# Every object built with -MD leaves a .d file naming the headers it actually included.
# A build is fresh iff for every object: mtime(obj) >= mtime(dep) for every dep that exists.
#
# Usage:   python3 tools/check_build_freshness.py BUILD_DIR
# Exit:    0 fresh | 1 stale objects found | 2 nothing to judge
import os, sys, glob

BS = chr(92)
NL = chr(10)

args = [a for a in sys.argv[1:] if not a.startswith("--")]
if not args:
    print("usage: check_build_freshness.py BUILD_DIR")
    sys.exit(2)
root = args[0]

dfiles = glob.glob(os.path.join(root, "**", "*.d"), recursive=True)
if not dfiles:
    print("no .d dep files under", root, "- the build recorded no header deps")
    sys.exit(2)

stale = []
checked = 0
for df in dfiles:
    try:
        txt = open(df, errors="replace").read()
    except OSError:
        continue
    txt = txt.replace(BS + NL, "")   # join the backslash continuations
    for line in txt.split(NL):
        if ":" not in line:
            continue
        head, tail = line.split(":", 1)
        obj = head.strip()
        if not obj.endswith((".o", ".a")):
            continue
        p = obj if os.path.isabs(obj) else os.path.join(root, obj)
        if not os.path.exists(p):
            continue
        try:
            om = os.stat(p).st_mtime
        except OSError:
            continue
        checked += 1
        worst = None
        for d in tail.split():
            if not os.path.exists(d):
                continue
            try:
                dm = os.stat(d).st_mtime
            except OSError:
                continue
            if dm > om and (worst is None or dm > worst[1]):
                worst = (d, dm)
        if worst:
            stale.append((int(worst[1] - om), p, worst[0]))

print("dep files %d | objects checked %d | stale %d" % (len(dfiles), checked, len(stale)))
if not stale:
    print("FRESH: no object predates a header it depends on")
    sys.exit(0)
print("")
print("STALE - object older than a header it was compiled against:")
stale.sort(reverse=True)
for age, obj, dep in stale[:40]:
    print("  %-14s %-70s  <- newer header: %s" % (str(age) + "s ago", obj.replace(root + "/", ""), dep))
if len(stale) > 40:
    print("  ... %d more" % (len(stale) - 40))
sys.exit(1)
