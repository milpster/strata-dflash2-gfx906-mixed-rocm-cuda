#!/usr/bin/env python3
"""Derive the FAULT-VALIDATION configs from prod-config-staged-fix-20261127.json.

Work copy (arms ON/OFF): exe -> the worktree binary, log -> the window log,
conversation-cache-dir -> the window cache, conversation-cache-disk-mib 24576 -> 40960.
Pin copy  (arm PIN):     log and conversation-cache-dir only; exe stays the promoted pin.
Both copies also gain one INSET argument, --conversation-cache-slots 16 (deviation D1, see below).
Every other key and argv element is asserted unchanged.
Runbook: bench/fault-va/out/fault-validation-runbook-2026-11-28.md sec 2b.

D1 (added 2026-11-28 during the window): the base config carries no --conversation-cache-slots, so the
disk tier's max_entries fell back to its default 4 (generate.cpp:1036 default, :14108 passes it,
conversation_disk_cache.cpp:353 evicts over it) and the dec144k control leg's generations evicted two
of the three 48k seed generations ("evicted=1" on the 5th and 6th park of the first ON boot). That
made the runbook's three disk restores per boot unreachable. 24 entries hold 4 boots x (3 seeds + 1
dec144k generation) plus slack; --conversation-cache-ram-mib 512 still bounds the bytes and the
--conversation-cache-disk-mib 40960 budget still bounds the volume.
"""
import json
BASE = "/mnt/srcds/Strata/prod-config-staged-fix-20261127.json"
WORK = "/mnt/srcds/Strata/prod-config-staged-fix-faultval-work.json"
PIN  = "/mnt/srcds/Strata/prod-config-staged-fix-faultval-pin.json"
LOGW = "/mnt/srcds/Strata/logs/engine-prod-faultval-work.log"
LOGP = "/mnt/srcds/Strata/logs/engine-prod-faultval-pin.log"
CACHE = "/mnt/srcds/Strata/run/fault-val-cache"
SLOTS = "24"   # 4 boots x up to 4 generations per arm (3 seeds + the dec144k generation) plus slack

def derive(out, exe, log, cache, disk_mib, slots=SLOTS):
    base = json.load(open(BASE))
    base_args = list(base["args"])
    args = list(base_args)
    want = {}
    def setarg(key, val):
        i = args.index(key); want[i + 1] = val; args[i + 1] = val
    if cache: setarg("--conversation-cache-dir", cache)
    if disk_mib: setarg("--conversation-cache-disk-mib", disk_mib)
    diffs = [i for i, (a, b) in enumerate(zip(base_args, args)) if a != b]
    assert sorted(diffs) == sorted(want), diffs          # only the intended args moved
    # the one insertion, at a documented offset, after the value edits above are verified.
    # args (edits applied) must equal base_args except at the verified positions, so the
    # insertion is proven to add exactly two elements and move nothing else.
    edited = list(args)
    ins = edited.index("--conversation-cache-mib") + 2
    args = edited[:ins] + ["--conversation-cache-slots", slots] + edited[ins:]
    assert args[:ins] + args[ins + 2:] == edited and args[ins:ins + 2] == ["--conversation-cache-slots", slots]
    cfg = json.loads(json.dumps(base))
    cfg["args"] = args
    if exe: cfg["exe"] = exe
    if log: cfg["log"] = log
    allowed = {"log"}
    if exe: allowed.add("exe")
    for k in set(base) | set(cfg):
        if k != "args":
            assert (base[k] == cfg[k]) == (k not in allowed), k
    json.dump(cfg, open(out, "w"), indent=2)
    print("wrote", out, "changed args", sorted(diffs), "+ inserted --conversation-cache-slots", slots)

derive(WORK, "/mnt/srcds/Strata-wt-helper-ipc/build-906/strata", LOGW, CACHE, "40960")
derive(PIN,  None, LOGP, CACHE + "-pin", "40960")
