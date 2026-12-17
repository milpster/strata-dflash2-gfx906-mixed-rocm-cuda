import re
L = "/mnt/srcds/Strata/launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh"
txt = open(L).read()
# BIN line: keep the new default, drop the stale 2026-12-03 trailing comment
txt = re.sub(
    r'(BIN=\$\{STRATA_PROD_BIN:-"\$ROOT/run/candidate-pin-20261209-anchorfix-k1"\})\s+# 2026-12-03 \(operator order\): the fault fix is now the DEFAULT\..*\n',
    r'\1   # 2026-12-09: the castagna champion (see the comment block above; history: 2026-12-03 -> the Dec-1 ports champion 6e2b48f4, whose own line's lesson - bare-invocation defaults must track the promotion - is why this line was repointed)\n',
    txt, count=1)
# CONFIG line: same
txt = re.sub(
    r'(CONFIG=\$\{STRATA_PROD_CONFIG:-"\$ROOT/prod-config-20261208-park-gain-60000-ram-2048-armed\.json"\})\s+# 2026-12-03 \(operator order\): the Dec-1 champion config.*\n',
    r'\1   # 2026-12-09: the castagna window config (park-gain 60000, ram-mib 2048; history: 2026-12-03 -> e984da2a the ports champion config)\n',
    txt, count=1)
open(L, "w").write(txt)
print("stale comments trimmed")
