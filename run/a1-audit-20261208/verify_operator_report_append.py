#!/usr/bin/env python3
"""Check 5: operator-report append purity (pre-commit blob vs working tree)."""
import hashlib, subprocess
REPO="/mnt/srcds/Strata"
REL="bench/fault-va/out/operator-report-20261207-autonomous-window.md"
NL=b"\n"
old = subprocess.run(["git","-C",REPO,"show","39dd7708cb~1:"+REL],capture_output=True,check=True).stdout
new = open(REPO+"/"+REL,"rb").read()
print(f"old bytes {len(old)} new bytes {len(new)} delta {len(new)-len(old)}")
print(f"old sha256 {hashlib.sha256(old).hexdigest()}")
print(f"new sha256 {hashlib.sha256(new).hexdigest()}")
print(f"old is exact byte prefix of new: {new.startswith(old)}")
print("old ends newline:", old.endswith(NL), " new ends newline:", new.endswith(NL))
print("---- added region ----")
print(new[len(old):].decode() if new.startswith(old) else "NOT A PURE APPEND")
print("---- heading count ----", new.decode().count("CORRECTION to"))
