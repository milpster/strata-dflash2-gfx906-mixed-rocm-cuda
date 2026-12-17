import json

ROOT = "/mnt/srcds/Strata"

# (1) the armed config env block (what actually reaches the engine)
cfg = json.load(open(ROOT + "/prod-config-20261208-park-gain-60000-ram-2048-armed.json"))
env_block = sorted(cfg.get("env", {}))
print("armed config env block:", env_block)
print("exe:", cfg.get("exe"))

# (2) the standing launcher: repoint BIN + CONFIG defaults, with dated comments
L = ROOT + "/launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh"
txt = open(L).read()
old_bin = 'BIN=${STRATA_PROD_BIN:-"$ROOT/run/candidate-pin-20261201-upstream-ports"}'
new_bin = (
    '# 2026-12-09 (operator pre-decision, executed on the PASS battery): the castagna\n'
    '# apply-window champion - anchorfix-k1 engine 76fdc2f4 (the anchor-mount fix +\n'
    '# STRATA_COLD_FILL_LEND_K=1, ONE binary) + helper 9d16742d; park-gain 60000 +\n'
    '# conversation-ram-mib 2048 + STRATA_GEN_ANCHOR=1 (config env block). Previous\n'
    '# default: the 2026-12-01 upstream-ports champion 6e2b48f4 (rollback: env triple,\n'
    '# absolute paths, see CHAMPION.md).\n'
    'BIN=${STRATA_PROD_BIN:-"$ROOT/run/candidate-pin-20261209-anchorfix-k1"}'
)
assert txt.count(old_bin) == 1, "BIN anchor not found exactly once"
txt = txt.replace(old_bin, new_bin)
old_cfg = 'CONFIG=${STRATA_PROD_CONFIG:-"$ROOT/prod-config-champion-20261201-ports.json"}'
new_cfg = (
    '# 2026-12-09: the promoted castagna window config (park-gain 60000, ram-mib 2048,\n'
    '# exe -> the pin engine, env STRATA_GEN_ANCHOR=1 + STRATA_GEN_ANCHOR_MIN_TOKENS=16384).\n'
    'CONFIG=${STRATA_PROD_CONFIG:-"$ROOT/prod-config-20261208-park-gain-60000-ram-2048-armed.json"}'
)
assert txt.count(old_cfg) == 1, "CONFIG anchor not found exactly once"
txt = txt.replace(old_cfg, new_cfg)
open(L, "w").write(txt)
print("launcher repointed")

# (3) CHAMPION.md: prepend the promotion section right after the title
MD = ROOT + "/CHAMPION.md"
md = open(MD).read()
section = """
## PROMOTED 2026-12-09 ~19:37Z (operator pre-decision 2026-12-09, "already mark lent1 for
promotion to champion/prod"; executed on the PASS verification battery): the anchorfix-k1
engine serves prod

Engine **76fdc2f4f5bac498f70569183e27189fc788033dc8fa0d07e4fdd3d67f8346ba**
(`run/candidate-pin-20261209-anchorfix-k1/rpcw-hip/strata`; source: the helper-ipc-diet
worktree @ **f237b1573d**, built `build-906-k1` with the canonical gfx906 configure +
`-DSTRATA_COLD_FILL_LEND_K=1` — **one binary carrying both** the anchor-mount fix
(`dd59c56630` the best() lookup over ckpt_prefixes + both fill sites, `d36df99886` the
restore-side consumer, `5fe335ff68` the gated trace) and the k=1 cold-fill lend flip) +
helper **9d16742d5f30e9c1…** (byte-identical copy; both shas in the pin's PIN-SHAS.txt) +
config `prod-config-20261208-park-gain-60000-ram-2048-armed.json` (THREE diffs vs the
2026-12-01 champion config: park-gain 4096→60000, conversation-ram-mib 512→2048, exe → the
pin engine; its env block carries STRATA_GEN_ANCHOR=1 + STRATA_GEN_ANCHOR_MIN_TOKENS=16384).
The window booted through the sha-guarded clone
`launch-prod-anchorfix-k1-parkgain60k-ram2048-armed-20261209.sh`; at promotion the standing
launcher's BIN/CONFIG defaults were repointed to this pin + config, so a bare boot lands on
this tuple.

**Verified.** Boot identity exact (engine /proc exe sha 76fdc2f4, the park-gain 60000 +
ram-mib 2048 cmdline, the machine-facts ldd, the RAM-ceiling 2048 echo, the gen-anchor echo,
the k=1 cold-fill arithmetic cap 14.86 == filled 14.86 GiB — impossible under the k=2
reserve; the "2 x lent 29.78" boot-line label is stale text from the k commit, the arithmetic
is the proof); real completions round-trip; the verification battery **5a-5f PASS**
(`bench/fault-va/out/apply-window-20261209-battery/`: the 60k write gate live, every
continuation mounts at a deep published pair — never the 16384 lattice floor — the switch
case mounts at its own newest anchor 206315-of-206447, anchor-less restores keep the old
rule, the all-or-nothing RAM ceiling holds, the RAM park proven `parked=1`); the fix's own
oracle review **APPROVED** (the p≥n residual closed: the anchor mounts in both prompt
shapes; no regression). k=1 speed carries on the frozen oracle-approved record (+2.5%
prefill, +9/+11.4% TG, byte-identical temp-0 replies) — NOT re-measured this window per the
plan.

**Honest open items.** The from-RAM restore wall was not exercised this window (no
RAM-parked conversation was evicted from the live KV pool; the old champion's 198.5 ms at
6646 tokens stands on record); the 24.6k-token leg parked disk-only vs the plan's ≤~80k
RAM expectation (a bytes-field discrepancy, ~124 vs ~15 KiB/token, flagged to the
partial_ram_restore lane — the next work, parked plan
`bench/fault-va/out/partial_ram_restore_for_conversation_cache-plan-20261208.md`).

**Rollback** (one boot to the 2026-12-01 upstream-ports champion; ABSOLUTE paths required):

```sh
cd /mnt/srcds/Strata && ./stop-prod.sh
STRATA_PROD_BIN=/mnt/srcds/Strata/run/candidate-pin-20261201-upstream-ports \\
STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-champion-20261201-ports.json \\
STRATA_PROD_HELPER_FILL_MIB=7500 setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh >> logs/rollback-boot.log 2>&1 &
```

"""
anchor = "# Champion configuration\n"
assert md.startswith(anchor), "CHAMPION.md title anchor missing"
md = md.replace(anchor, anchor + section, 1)
open(MD, "w").write(md)
print("CHAMPION.md promoted section prepended")

# (4) CHAMPION.json: update the pointer fields + rollback
CJ = ROOT + "/CHAMPION.json"
cj = json.load(open(CJ))
cj["updated"] = "2026-12-09"
cj["prod_config"] = "prod-config-20261208-park-gain-60000-ram-2048-armed.json"
cj["engine_path"] = "run/candidate-pin-20261209-anchorfix-k1/rpcw-hip/strata"
cj["engine_real_path"] = (
    "Strata-wt-helper-ipc/build-906-k1/strata (gfx906; helper-ipc-diet @ f237b1573d: "
    "the anchor-mount fix dd59c56630 + fill sites + d36df99886 + 5fe335ff68, and the "
    "configurable STRATA_COLD_FILL_LEND_K compiled =1; canonical gfx906 configure, ldd per machine facts)"
)
cj["engine_sha256"] = "76fdc2f4f5bac498f70569183e27189fc788033dc8fa0d07e4fdd3d67f8346ba"
cj["helper_path"] = "run/candidate-pin-20261209-anchorfix-k1/rpcw-cuda/strata-expert-helper"
cj["engine_commit"] = (
    "f237b1573d (worktree helper-ipc-diet: dd59c56630 the ckpt_prefixes lookup + both "
    "fill sites, d36df99886 the restore consumer, 5fe335ff68 the gated trace, f237b1573d "
    "the k option compiled with STRATA_COLD_FILL_LEND_K=1; built build-906-k1; the "
    "battery verified the combined behavior live)"
)
cj["engine_note"] = (
    "one binary, two changes: the anchor-mount fix (continuations mount at the deepest "
    "published checkpoint pair, not the 16384 lattice floor - battery 5b/5c PASS) + the k=1 "
    "cold-fill lend flip (frozen oracle-approved speed record +2.5% prefill +9/+11.4% TG, "
    "byte-identical temp-0 replies; live proof = the boot cold-fill arithmetic cap 14.86 == "
    "filled 14.86 GiB - the '2 x lent' label in the boot line is stale text, the arithmetic is k=1)"
)
cj["rollback"] = {
    "previous_config": "/mnt/srcds/Strata/prod-config-champion-20261201-ports.json",
    "previous_pin_dir": "/mnt/srcds/Strata/run/candidate-pin-20261201-upstream-ports",
    "engine_sha256": "6e2b48f45d26fa2095c61909dd7d6f574d058fe7cab9b3a9a7a5f951a9bca70c",
    "helper_sha256": "9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2",
    "helper_fill_mib": 7500,
    "helper_pack_shard": "/mnt/srcds/ai/Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf",
    "note": (
        "ABSOLUTE paths required (the server runs from run/port0218-server); the standing "
        "launcher's defaults now point at the 2026-12-09 champion, so rollback uses the env "
        "triple: STRATA_PROD_BIN + STRATA_PROD_CONFIG (absolute) + STRATA_PROD_HELPER_FILL_MIB=7500"
    ),
}
cj["prod_env_additions"] = env_block
cj["cold_fill_expected"] = (
    "cap 14.86 of 31.98 GiB usable; filled 14.86 GiB, HARD pins (k=1: cap == filled is the "
    "proof; the boot line's '2 x lent' label is stale text from the k commit)"
)
cj["state"] = (
    "prod serving the 2026-12-09 anchorfix-k1 castagna champion since ~19:37Z (operator "
    "pre-decision executed on the PASS battery 5a-5f; the fix's own oracle review APPROVED; "
    "the window booted through the sha-guarded armed clone, the standing launcher defaults "
    "repointed at promotion). Open: the from-RAM restore wall unmeasured this window; the "
    "24.6k disk-only park vs the <=80k RAM expectation - both flagged to the "
    "partial_ram_restore lane (the next queued work)"
)
cj["conversation_cache"] = {
    "park_gain_tokens": 60000,
    "ram_mib": 2048,
    "disk_mib": 24576,
    "min_tokens": 2048,
    "gen_anchor": "STRATA_GEN_ANCHOR=1, min 16384 (config env block)",
}
json.dump(cj, open(CJ, "w"), indent=2)
print("CHAMPION.json updated")