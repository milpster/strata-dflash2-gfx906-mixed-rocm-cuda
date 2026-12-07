import sys
p = "/mnt/srcds/Strata/bench/fault-va/speed_compare_20261209.sh"
s = open(p).read()
subs = [
 ('BASE="$ROOT/bench/fault-va/out/speed-compare-20261209"',
  'BASE="${SCBASE:-$ROOT/bench/fault-va/out/speed-compare-20261209}"'),
 ('CONVCACHE="$ROOT/run/speed-compare-cache-20261209/$ARM"',
  'CONVCACHE="${SCCACHE_ROOT:-$ROOT/run/speed-compare-cache-20261209}/$ARM"'),
 ('case "$cmd" in\n  prep)',
  'case "$cmd" in\n  wipe)\n    rm -rf "$CONVCACHE"; say "conv cache wiped: $CONVCACHE"\n    ;;\n  prep)'),
]
for a, b in subs:
    assert s.count(a) == 1, (a, s.count(a))
    s = s.replace(a, b)
n = s.count("prep|boot|leg|cycle|stop|verdict")
assert n == 2, n
s = s.replace("prep|boot|leg|cycle|stop|verdict", "prep|wipe|boot|leg|cycle|stop|verdict")
open(p, "w").write(s)
print("edits applied")