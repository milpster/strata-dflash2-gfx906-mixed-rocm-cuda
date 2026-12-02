# MTP draft layer — fetch + pack record (2026-12-02)

Operator-approved D1: the hard prerequisite for the stage-4 F3 window (P1 in
bench/fault-va/out/stage4-f3-armset-2026-12-02.md). CPU/disk/network only — no engine build, no boot,
nothing touching :8009. Executed on the main tree at fixer/castagna-p1-p5-20261202.

## Pinned revision

| field | value |
|---|---|
| repo | `Qwen/Qwen3.8-Flash-Next` (Hugging Face) |
| pinned revision | `de4b8e4d43b917e7706784d8bb445c9af86a3540` (tools/mtp_fetch.py:40 `PINNED_REVISION`) |
| tensors fetched | 31 `mtp.*` over 28 shards |
| fetch bytes | 5,214,301,696 (5.214 GB) — matches the doc's manifest-derived 5.2 GB estimate |
| STRATA_MTP_REVISION | unset (the pin was used); no "unpinned" fallback line in the log |

The revision is recorded in `/mnt/srcds/ai/mtp/mtp-inventory.json` ("repo": .../resolve/de4b8e4d.../).

## Canonical artifact location — the choice

**`/mnt/srcds/ai/mtp/`** (fetch dir + gguf), **`/mnt/srcds/ai/mtp/rt/`** (runtime dir).

Reason: this is the layout docs/GYRO.md:222-228 and docs/ORCA.md:42-43 prescribe verbatim
(`--out mtp` / `--src mtp` / `--out mtp/rt` / `cp data/draft_vocab.bin mtp/rt/draft_vocab.bin`), and
`/mnt/srcds/ai/` is where this box keeps the model packs and their per-model dirs
(`/mnt/srcds/ai/{iq3s,iq3xxs-ud}/dense.bin`, and `/mnt/srcds/ai/*.gguf`). The MTP layer is canonical-model
data, not a per-checkout build artifact, so it does not belong under a worktree.

## Tool invocations (exactly as run, from /mnt/srcds/Strata)

```sh
python3 tools/mtp_fetch.py inventory --out /mnt/srcds/ai/mtp
python3 tools/mtp_fetch.py fetch     --out /mnt/srcds/ai/mtp
python3 tools/mtp_fetch.py verify    --out /mnt/srcds/ai/mtp
python3 tools/mtp_pack.py --src /mnt/srcds/ai/mtp --experts q2_0 --out /mnt/srcds/ai/mtp/mtp-q2_0.gguf
python3 tools/mtp_rt.py --gguf /mnt/srcds/ai/mtp/mtp-q2_0.gguf --out /mnt/srcds/ai/mtp/rt
cp data/draft_vocab.bin /mnt/srcds/ai/mtp/rt/draft_vocab.bin
```

`fetch` exit 0; `verify` exit 0 (all 31 tensors match the pinned revision's SHA256 table, empty bad list);
`pack` exit 0 ("wrote ... 0.889 GB of tensor data"); `mtp_rt` exit 0.

## Artifacts (sha256 + size)

| path | bytes | sha256 |
|---|---:|---|
| `/mnt/srcds/ai/mtp/mtp-q2_0.gguf` | 889,017,216 | `a22206a4d74eafbf31063a84610292535fb3b49af9a339963817fd04aed81e4d` |
| `/mnt/srcds/ai/mtp/rt/dense.bin` | 116,099,072 | `c724dc0b0822ada5d2977bf5bde821605feabaa64ea2e0045b67ca656329070a` |
| `/mnt/srcds/ai/mtp/rt/experts.bin` | 707,788,800 | `09398406be61f1f54c93861f449e48b8df0bfccbc9ec9b2b7636775a6ea9244f` |
| `/mnt/srcds/ai/mtp/rt/dense.txt` | 1,851 | `991456cf4eb266eb8a888c349e548d11bc640f5dbd9149439aa9786af0f732fd` |
| `/mnt/srcds/ai/mtp/rt/draft_vocab.bin` | 425,196 | `b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91` |
| `/mnt/srcds/ai/mtp/mtp-manifest.json` | 11,643 | `1ad281ed87ad9cd42f9c048e9c49172165ea714a600d15f1d80cd0a02db12328` |
| `/mnt/srcds/ai/mtp/mtp-inventory.json` | 7,514 | `09a2cae54f5c8624d828597ec0788ef14be26eff5c1710b0281875ba18fd15cc` |
| `/mnt/srcds/ai/mtp/mtp-inventory.md` | 2,437 | `8e3ca07f66782ae85881a627357c2ea1c9e62260eb1b7c376e9760d78b487645` |
| `/mnt/srcds/ai/mtp/mtp-q2_0.gguf.report.json` | 3,590 | `ce7c7c322ebeed0719e030a5979fd7b96c582dc64e902f9319f17d790df25abd` |
| `/mnt/srcds/ai/mtp/tensors/` (31 files) | 5,214,306,570 | tree digest `402116c3e26c1e643cb0a6c4f0a5e3bed3a8975a2613f490c956533ebd5d198b` |

Per-tensor sha256s are in `/mnt/srcds/ai/mtp/mtp-manifest.json` (each entry carries name, dtype, shape,
shard, start, end, bytes, sha256) — that file is the authority; `verify` re-checks against it.

Runtime-file sizes check against the loader:
- `experts.bin` = 512 × BLOB(1,382,400) = 707,788,800 B exactly (include/strata/kernels/cpu/expert.hpp:49;
  mtp.cpp:334 computes the same `g.n_expert * BLOB`).
- `dense.bin` is indexed by `dense.txt` — 29 lines, last entry ends at 116,058,112 + 40,960 = 116,099,072 =
  the file size exactly (mtp.cpp:304-315 reads the index, :316-317 reads the blob).

## draft_vocab — resolved, copied in

`data/draft_vocab.bin` exists (425,196 B = 106,299 token ids, the 415 KiB file from the round-6 P1 note) and is
**copied into the runtime dir** as `rt/draft_vocab.bin` (same sha256, byte-identical).

That is the required form for these arms, not a convenience: `MtpDrafter::vocab_file()` defaults to
`<rt>/draft_vocab.bin` (include/strata/core/mtp.hpp:283) and `generate.cpp:6372` gates `mtp_first_ok` on
`<mtp>/draft_vocab.bin` existing — the drafter placement the A0b arm sets with `STRATA_MTP_STAGE0=1` needs
that file present in the `--mtp` dir. So the arms pass **`--mtp` only**; `--mtp-draft-vocab` is not needed
(and passing it would be equivalent, generate.cpp:4198 -> mtp.set_draft_vocab at :7822).

## The exact args the stage-4 arms use

```
--mtp /mnt/srcds/ai/mtp/rt --spec 5
```

No `--mtp-draft-vocab` (the file is in the runtime dir). `--mtp` is the **rt/** dir, never the gguf and never
the fetch dir: mtp.cpp:304/:316 read `dense.txt`+`dense.bin` and mtp.cpp:334 reads `experts.bin` from
`rt_dir` only.

## Disk

| point | avail |
|---|---:|
| before (inventory start) | 53 G (56,444,911,616 B) |
| after (all artifacts) | 44 G (46,734,077,952 B) |

Footprint of the whole MTP dir: **6.5 GiB** (fetch tensors 4.9 G + gguf 848 M + rt 786 M).
Note: total filesystem movement is ~8.7 GiB, larger than my footprint — the rest is other activity on the
box during the window (prod conversation-cache sessions under `run/prod-staged-fix-cache/`, and
`_deps/strata_llamacpp-src` git pack churn in the worktrees), not this task. Nothing was deleted or moved;
`/mnt/srcds/ai/mtp` did not exist before (only `{iq3s,iq3xxs-ud}/dense.bin` did, unchanged).

## Tooling quirks hit

1. `mtp_fetch.py --help` and `mtp_fetch.py fetch --help` print the same page: the subcommand is positional
   and `--out` is a top-level option, so `--out` must come after the subcommand name (or before it — both
   parse; `fetch --help` just re-prints the shared usage).
2. `mtp_rt.py` writes a 29-line `dense.txt` while the fetch/pack cover 31 tensors — the two routed expert
   tensors go to `experts.bin` instead of the dense index, so 29 is correct, not a missing-tensor symptom.
3. The pack's own "0.889 GB of tensor data" is decimal (889,014,272 B tensor sum); the file on disk is
   889,017,216 B (the GGUF header/metadata overhead), and `du` shows 848 MiB. All three are consistent; the
   doc's "~0.71 GB" estimate was for the expert payload alone (235.9 + 471.9 MB), so the finished gguf is
   ~0.85 GiB.
4. `fetch` leaves a 0-byte `.mtp_fetch.lock` in the out dir (its own re-entrancy lock, harmless).
5. `bench/fault-va/out/` is gitignored (`bench/fault-va/.gitignore:3`), so this record needed `git add -f`.
