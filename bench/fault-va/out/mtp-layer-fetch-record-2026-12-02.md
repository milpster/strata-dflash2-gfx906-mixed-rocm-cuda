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
| `/mnt/srcds/ai/mtp/tensors/` (32 entries) | 5,214,306,570 | per-tensor, in `mtp-manifest.json` (see below) |

Per-tensor sha256s are in `/mnt/srcds/ai/mtp/mtp-manifest.json` (each entry carries name, dtype, shape,
shard, start, end, bytes, sha256) — that file is the authority; `verify` re-checks against it.

The tensors dir holds **32 entries, not 31**: 31 `.bin` tensors plus `tensors/verified.json` (4,874 B, the
fetch tool's verify stamp). The 4,874 B of `verified.json` are **included** in the 5,214,306,570 B quoted
above, which is why that total exceeds the 5,214,301,696 B sum of the tensor payloads by exactly that amount.

The tree digest `402116c3e26c1e643cb0a6c4f0a5e3bed3a8975a2613f490c956533ebd5d198b` quoted in an earlier
draft is **dropped**: it is not the sha256 of `verified.json`, of the manifest, of the sorted `sha256sum`
lines, or of any concat recipe, and `tools/mtp_fetch.py` defines no tree digest at all. The evidence that
the fetch is intact is the 31/31 per-tensor manifest match, independently reproduced by the oracle.

Runtime-file sizes check against the loader:
- `experts.bin` = 512 × BLOB(1,382,400) = 707,788,800 B exactly (include/strata/kernels/cpu/expert.hpp:49;
  mtp.cpp:334 computes the same `g.n_expert * BLOB`).
- `dense.bin` is indexed by `dense.txt` — 29 lines, last entry ends at 116,058,112 + 40,960 = 116,099,072 =
  the file size exactly (mtp.cpp:304-315 reads the index, :316-317 reads the blob).

## draft_vocab — resolved, copied in

`data/draft_vocab.bin` exists (425,196 B = 106,299 token ids, the 415 KiB file from the round-6 P1 note) and is
**copied into the runtime dir** as `rt/draft_vocab.bin` (same sha256, byte-identical).

The copy keeps the `--mtp`-only form valid: `MtpDrafter::vocab_file()` defaults to `<rt>/draft_vocab.bin`
(include/strata/core/mtp.hpp:283) and `mtp_first_ok` falls back to `<mtp>/draft_vocab.bin` when no flag is
set — the drafter placement the A0b arm sets with `STRATA_MTP_STAGE0=1` needs a subset file on one of those
two paths. The generated arm configs nevertheless carry the **flag** form; see the args section below, which
also records that both forms boot and are equivalent.

## The exact args the stage-4 arms use

The generated arm configs carry the **flag** form (read from `bench/ab-v0210/rpcprof/arm-a0b.json` on the
worktree):

```
--mtp /mnt/srcds/ai/mtp/rt --mtp-draft-vocab /mnt/srcds/Strata-wt-helper-ipc/data/draft_vocab.bin --spec 5
```

`--mtp` is the **rt/** dir, never the gguf and never the fetch dir: mtp.cpp:304/:316 read
`dense.txt`+`dense.bin` and mtp.cpp:334 reads `experts.bin` from `rt_dir` only.

### Both forms boot, and they are equivalent

`--mtp DIR` alone and `--mtp DIR --mtp-draft-vocab FILE` are interchangeable for these arms (oracle rounds 9
and 10 verified this independently). `mtp_first_ok` is either-or: the flag path when it is set, the
`<mtp>/draft_vocab.bin` fallback when it is not (generate.cpp:6477-6487 worktree / :6368-6372 main tree).
The loader then takes `vocab_file()` = `<rt>/draft_vocab.bin` unless the flag set a path
(include/strata/core/mtp.hpp:283). All three copies of the subset — main tree `data/draft_vocab.bin`, worktree
`data/draft_vocab.bin`, and `rt/draft_vocab.bin` — are sha-identical `b1e1d3a7...`.

The configs carry the flag form because that is the F3 doc's specced delta, and because it is robust if the rt
copy is ever re-packed or removed: the flag names its own file instead of depending on a file inside the
runtime dir.

### The runtime-path placeholder is resolved

The arms once carried the placeholder `__MTP_RT_DIR_PENDING__` for the runtime path. It is **RESOLVED**: fill
commit `8f41f73a13` on `helper-ipc-diet` regenerated the arms against `/mnt/srcds/ai/mtp/rt` and the
validator reports 0 artifact-pending. The arms as they now stand therefore carry
`--mtp /mnt/srcds/ai/mtp/rt --mtp-draft-vocab /mnt/srcds/Strata-wt-helper-ipc/data/draft_vocab.bin`.

Provenance of the line cites: every `generate.cpp` line number in this record is a **main-tree** number. On
the worktree — whose engine the stage-4 arms actually boot — the same sites are `:4267` (the
`--mtp-draft-vocab` parse), `:7931` (`set_draft_vocab`), and `:6477-6487` (`mtp_first_ok`).

## Disk

| point | avail |
|---|---:|
| before (inventory start) | 53 G (56,444,911,616 B) |
| after (all artifacts) | 44 G (46,734,077,952 B) |

The measured before/after delta is 9,710,833,664 B = **9.04 GiB** (an earlier draft said ~8.7 GiB; that
figure was wrong). The whole MTP dir accounts for **6.45 GiB** (fetch tensors 4.9 G + gguf 848 M + rt 786 M),
so **~2.59 GiB** of the movement is other activity on the box during the window: 16 conversation-cache files
under `run/prod-staged-fix-cache/` (ring-128..130, 20:04-20:05). That attribution's kind was verified
honest. Nothing was deleted or moved; `/mnt/srcds/ai/mtp` did not exist before (only
`{iq3s,iq3xxs-ud}/dense.bin` did, unchanged).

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

## Oracle round 10 — provenance

The substance was fully verified by the oracle: every hash re-checked, the pinned revision, the layout
choice, the loader mechanics, and the draft-vocab equivalence. The record-accuracy items it raised — the
flag-vs-rt-form args statement, the unreproducible tree digest, the 32-entry tensors dir, the disk delta,
and the main-tree-vs-worktree line cites — are folded in by this commit.
