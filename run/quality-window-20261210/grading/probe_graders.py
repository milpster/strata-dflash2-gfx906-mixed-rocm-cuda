#!/usr/bin/env python3
"""Readiness probe for the Strata quality-window graders.

Checks that evalplus (Part A) and livecodebench codegen_metrics (Part B)
are importable in this interpreter and prints their versions. Makes no
network calls and installs nothing. Exit 0 only if both graders import.
"""
import importlib
import importlib.metadata as md
import sys

def version(name):
    for candidate in (name, name.replace("_", "-")):
        try:
            return md.version(candidate)
        except md.PackageNotFoundError:
            continue
    return "unknown"

def probe(module, label):
    try:
        mod = importlib.import_module(module)
    except Exception as exc:
        print(f"{label}: MISSING ({type(exc).__name__}: {exc})")
        return False
    print(f"{label}: present version={version(module)} file={getattr(mod, '__file__', '?')}")
    return True

def main():
    print(f"interpreter: {sys.executable}")
    print(f"python: {sys.version.split()[0]}")
    ok = probe("evalplus", "evalplus")
    ok = probe("livecodebench", "livecodebench") and ok
    if "livecodebench" not in sys.modules:
        print("codegen_metrics: not importable (livecodebench absent)")
    print(f"verdict: {'READY' if ok else 'NOT READY'}")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
