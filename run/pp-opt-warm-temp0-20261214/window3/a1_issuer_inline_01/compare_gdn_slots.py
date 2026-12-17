import sys, os
d = sys.argv[1]
def gdn(leg):
    p = os.path.join(d, "leg_%s.engine-log.txt" % leg)
    t = open(p, "rb").read().replace(b"\0", b"").decode("utf-8", "replace")
    pre = "strata prefill: GDN_HASH "
    return [l[len(pre):].strip() for l in t.splitlines() if l.startswith(pre)]
legs = ["warmup", "warm_repeat_1", "warm_repeat_2"]
data = {l: gdn(l) for l in legs}
for l in legs:
    print("%s gdn_lines=%d" % (l, len(data[l])))
print()
for a, b in [(legs[0], legs[1]), (legs[0], legs[2]), (legs[1], legs[2])]:
    la, lb = data[a], data[b]
    n = min(len(la), len(lb))
    print("%s vs %s" % (a, b))
    if len(la) != len(lb):
        print("  UNALIGNED line counts %d vs %d" % (len(la), len(lb)))
    eq = 0
    first_slots = []
    for i in range(n):
        xa, xb = la[i].split(), lb[i].split()
        if len(xa) != len(xb):
            print("  line %d unaligned slot counts %d vs %d" % (i + 1, len(xa), len(xb)))
            continue
        diff = [j for j in range(len(xa)) if xa[j] != xb[j]]
        if not diff:
            eq += 1
        else:
            first_slots.append((i + 1, diff[0], xa[diff[0]], xb[diff[0]]))
    print("  identical_lines=%d/%d" % (eq, n))
    if first_slots:
        print("  first differing zero-based slot per line (first 10): %s" % first_slots[:10])
        print("  first differing slot overall: line=%d slot=%d a=%s b=%s" % first_slots[0])
    else:
        print("  all aligned lines identical")
