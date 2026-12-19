#!/usr/bin/env python3
"""Pure-Python dry test for the isolated STRATA_LOG_TOKENS hook.

No boot, no :8009, no GPU read.  Extracts the hook block from the isolated
serve/server.py verbatim and checks:
  1. STRATA_LOG_TOKENS unset -> no file is opened and no line is written.
  2. STRATA_LOG_TOKENS set   -> T <id> lines are appended and phase0_window
     parses the exact ids; their sha256 matches an independent computation.
  3. all three T parse sites in the file call the hook.
"""
import hashlib
import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SERVER = ROOT / "serve" / "server.py"
PHASE0 = ROOT / "phase0_window.py"
BEGIN = "# --- STRATA_LOG_TOKENS_BEGIN"
END = "# --- STRATA_LOG_TOKENS_END"
CALL = "log_token_line(line)"


def load_phase0():
    spec = importlib.util.spec_from_file_location("phase0_window", PHASE0)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def hook_block():
    text = SERVER.read_text(encoding="utf-8")
    i = text.index(BEGIN)
    j = text.index(END, i)
    return text[i:j + len(END)], text


class NoOpen:
    def __call__(self, *args, **kwargs):
        raise AssertionError("unset STRATA_LOG_TOKENS called open()")


def test_unset(block):
    os.environ.pop("STRATA_LOG_TOKENS", None)
    ns = {"os": os, "open": NoOpen()}
    exec(compile(block, str(SERVER), "exec"), ns)
    assert ns["_TOKEN_LOG"] is None, "_TOKEN_LOG is not None while unset"
    ns["log_token_line"]("T 1")
    print("unset: no open(), _TOKEN_LOG is None, log_token_line is a no-op")


def test_set(block, phase0):
    out = ROOT / "evidence" / "token-hook-set-probe.log"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    os.environ["STRATA_LOG_TOKENS"] = str(out)
    try:
        ns = {"os": os}
        exec(compile(block, str(SERVER), "exec"), ns)
        assert ns["_TOKEN_LOG"] is not None, "_TOKEN_LOG is None while set"
        for line in ("T 12345\n", "T 999\n", "T 7 42\n", "T 42"):
            ns["log_token_line"](line)
        ns["_TOKEN_LOG"].flush()
    finally:
        os.environ.pop("STRATA_LOG_TOKENS", None)
    text = out.read_text(encoding="utf-8")
    ids = phase0.parse_token_ids(text)
    expect = [12345, 999, 42, 42]
    assert ids == expect, f"parsed {ids} != {expect}"
    got = phase0.sha256_text(",".join(str(t) for t in ids))
    want = hashlib.sha256(b"12345,999,42,42").hexdigest()
    assert got == want, f"sha {got} != {want}"
    print(f"set: bytes={len(text)} ids={ids}")
    print(f"set: sha256={got} (matches independent computation)")


def main():
    block, text = hook_block()
    calls = text.count(CALL)
    assert calls == 3, f"expected 3 T-site calls, found {calls}"
    print(f"call sites: {calls} x {CALL}")
    phase0 = load_phase0()
    test_unset(block)
    test_set(block, phase0)
    print("PASS: hook is closed when unset, exact when set")


if __name__ == "__main__":
    main()