#!/usr/bin/env python3
import sys
print("READY", flush=True)
for line in sys.stdin:
    line = line.strip()
    if line.startswith("GEN"):
        print("DONE 1 ok " + str(line.count(",") + 1) + " tokens", flush=True)
    elif line == "QUIT":
        break
print("%-24s 3 rounds of 8, drafts accepted 20 of 24 (0.833), 2.50 tokens per round" % "spec decode", flush=True)
print("window sizes T1:4 T2:6 T4:8 T8:2  (min draft probability 0.00, draft-conf 0.00, cost rule 1)", flush=True)
print("spec cost table  T1: 12.50 ms  T2: 13.00 ms  T4: 14.50 ms  T8: 17.00 ms", flush=True)
