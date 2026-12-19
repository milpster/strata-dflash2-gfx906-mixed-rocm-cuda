# Boot adaptive-expert-swap stats — DIV-A1 withinboot window, 2026-12-03

Two A1 boots of the same build, differing only by `--adapt-every`:

- **Boot 1 = DIV-A1-LG** — default `--adapt-every` (adaptive expert-swap active).
  `logs/DIV-A1-LG-engine.log`
- **Boot 2 = DIV-A1-AD0** — `--adapt-every 0` (adaptive expert-swap disabled).
  `logs/DIV-A1-AD0-engine.log`

Both logs contain NUL bytes; all lines below were read through `tr -d '\0'`.

## Summary table

| boot | flag | swaps/window (per decode-timing line) | CPU experts / layer-window | tier state | final decode-timing line (verbatim) |
|---|---|---|---|---|---|
| DIV-A1-LG | default `--adapt-every` | 10.6, 6.2, 5.8, 5.2, 7.8, 10.4, 6.4, 4.6, 11.3, 7.6 (range 4.6–11.3, never 0) | varies 0.48–0.99 (final 0.68, 0.80 entries) | window tier + prompt tier on two channels; conversation disk tier ON; adaptive overlap off (not on a layer split) | see LG final below |
| DIV-A1-AD0 | `--adapt-every 0` | 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 (all 8 windows 0.0) | pinned 1.97 (2.89 entries), identical every window | window tier + prompt tier on two channels; conversation disk tier ON; adaptive overlap off (not on a layer split) | see AD0 final below |

Reading: with adaptation on, the engine continuously swaps experts (nonzero
swaps/window, fluctuating CPU-experts-per-layer-window). With `--adapt-every 0`
swaps stop entirely (0.0/window) and the resident CPU-expert set is frozen
(constant 1.97 / 2.89 entries across all eight timing windows) — the swap
machinery is off, so the pinned set never changes.

## Final decode-timing lines (verbatim)

Boot 1 DIV-A1-LG (last of 10 lines):

```
strata decode timing: 156 windows, avg T 3.85, 3.08 tokens/window, 90.07 ms/window = adapt wait 0.11 + verify 70.90 (GPU-reach wait 22.27 + per-layer host 9.03 [plan 2.60 actq 0.08 jobs 1.00 CPU 6.28] + stage 0.03) + commit/emit 1.39 + draft 17.65 + adapt join 0.00 + other 0.01; per layer-window: CPU experts 0.68 (0.80 entries), VRAM hits 33.82, PCIe 0.00; 7.6 swaps/window
```

Boot 2 DIV-A1-AD0 (last of 8 lines):

```
strata decode timing: 302 windows, avg T 3.62, 2.79 tokens/window, 84.94 ms/window = adapt wait 0.00 + verify 70.68 (GPU-reach wait 21.19 + per-layer host 10.83 [plan 2.55 actq 0.13 jobs 0.26 CPU 10.54] + stage 0.02) + commit/emit 2.00 + draft 12.26 + adapt join 0.00 + other 0.01; per layer-window: CPU experts 1.97 (2.89 entries), VRAM hits 29.53, PCIe 0.00; 0.0 swaps/window
```

## Raw matched lines (grep -iE 'swaps|CPU experts|adaptive|tier|adapt', NUL-stripped, first 20 per boot)

### DIV-A1-LG (boot 1) — 16 matches

```
31:strata generate: file tier (experts.bin): io prefetch stays off by default here: the page cache has room for 36% of the experts (it helps from 55%: 32 GB-class RAM, decode +20..34% measured); STRATA_IO_PREFETCH=1 turns it on anyway
54:expert-helper: two channels on /mnt/srcds/Strata/run/trial-spill40.sock + /mnt/srcds/Strata/run/trial-spill40-2.sock: the window tier (and the drafter lane) on the first, the prompt tier on the second - each channel fails on its own, the other keeps serving
74:strata serve: conversation cache: RAM ceiling 512 MiB (parked snapshots plus the retained K/V); a snapshot over it parks to disk only, and over it the least recently active conversations the disk tier published drop to disk (the active conversation is never dropped)
76:strata serve: conversation cache: disk tier ON at /home/srcds/strata-window-caches/DIV-A1-LG (direct I/O, budget 24576 MiB): generations=0 bytes=0 sidecars=0 orphan temps=0 orphan sidecars=0 corrupt=0 foreign=0
79:strata serve: adaptive overlap: off: not on a layer split
162:strata decode timing: 180 windows, avg T 3.88, 2.92 tokens/window, 100.42 ms/window = adapt wait 0.11 + verify 78.65 (GPU-reach wait 22.31 + per-layer host 10.88 [plan 2.74 actq 0.10 jobs 8.22 CPU 7.03] + stage 0.06) + commit/emit 1.42 + draft 20.23 + adapt join 0.00 + other 0.01; per layer-window: CPU experts 0.87 (1.04 entries), VRAM hits 33.83, PCIe 0.00; 10.6 swaps/window
171:strata decode timing: 300 windows, avg T 3.67, 2.66 tokens/window, 90.52 ms/window = adapt wait 0.10 + verify 72.73 (GPU-reach wait 21.85 + per-layer host 10.40 [plan 2.57 actq 0.07 jobs 4.54 CPU 6.19] + stage 0.05) + commit/emit 1.36 + draft 16.32 + adapt join 0.00 + other 0.01; per layer-window: CPU experts 0.61 (0.71 entries), VRAM hits 32.20, PCIe 0.00; 6.2 swaps/window
179:strata decode timing: 240 windows, avg T 3.51, 2.68 tokens/window, 86.07 ms/window = adapt wait 0.11 + verify 68.88 (GPU-reach wait 21.21 + per-layer host 9.14 [plan 2.40 actq 0.07 jobs 2.45 CPU 5.81] + stage 0.05) + commit/emit 1.36 + draft 15.71 + adapt join 0.00 + other 0.01; per layer-window: CPU experts 0.56 (0.64 entries), VRAM hits 30.96, PCIe 0.00; 5.8 swaps/window
187:strata decode timing: 234 windows, avg T 3.61, 2.62 tokens/window, 86.87 ms/window = adapt wait 0.11 + verify 69.90 (GPU-reach wait 22.06 + per-layer host 8.88 [plan 2.45 actq 0.06 jobs 2.05 CPU 5.75] + stage 0.05) + commit/emit 1.37 + draft 15.48 + adapt join 0.00 + other 0.01; per layer-window: CPU experts 0.49 (0.56 entries), VRAM hits 31.87, PCIe 0.00; 5.2 swaps/window
195:strata decode timing: 191 windows, avg T 3.71, 2.69 tokens/window, 91.52 ms/window = adapt wait 0.11 + verify 72.02 (GPU-reach wait 21.89 + per-layer host 9.07 [plan 2.54 actq 0.08 jobs 2.70 CPU 6.59] + stage 0.07) + commit/emit 1.42 + draft 17.96 + adapt join 0.00 + other 0.01; per layer-window: CPU experts 0.72 (0.82 entries), VRAM hits 32.36, PCIe 0.00; 7.8 swaps/window
213:strata decode timing: 134 windows, avg T 3.76, 2.82 tokens/window, 94.70 ms/window = adapt wait 0.11 + verify 74.47 (GPU-reach wait 21.85 + per-layer host 11.92 [plan 2.72 actq 0.10 jobs 4.30 CPU 7.14] + stage 0.04) + commit/emit 1.32 + draft 18.79 + adapt join 0.00 + other 0.01; per layer-window: CPU experts 0.98 (1.14 entries), VRAM hits 32.50, PCIe 0.00; 10.4 swaps/window
221:strata decode timing: 193 windows, avg T 3.84, 2.86 tokens/window, 89.17 ms/window = adapt wait 0.11 + verify 70.86 (GPU-reach wait 22.28 + per-layer host 8.96 [plan 2.63 actq 0.07 jobs 1.09 CPU 6.04] + stage 0.03) + commit/emit 1.41 + draft 16.78 + adapt join 0.00 + other 0.01; per layer-window: CPU experts 0.57 (0.66 entries), VRAM hits 33.92, PCIe 0.00; 6.4 swaps/window
229:strata decode timing: 187 windows, avg T 3.55, 2.74 tokens/window, 83.98 ms/window = adapt wait 0.11 + verify 67.35 (GPU-reach wait 21.30 + per-layer host 7.95 [plan 2.44 actq 0.07 jobs 0.74 CPU 5.67] + stage 0.02) + commit/emit 1.38 + draft 15.14 + adapt join 0.00 + other 0.01; per layer-window: CPU experts 0.48 (0.56 entries), VRAM hits 31.31, PCIe 0.00; 4.6 swaps/window
234:strata decode timing: 137 windows, avg T 3.94, 3.16 tokens/window, 97.16 ms/window = adapt wait 0.11 + verify 76.20 (GPU-reach wait 22.51 + per-layer host 11.59 [plan 2.77 actq 0.10 jobs 4.33 CPU 7.46] + stage 0.04) + commit/emit 1.41 + draft 19.43 + adapt join 0.00 + other 0.01; per layer-window: CPU experts 0.99 (1.19 entries), VRAM hits 33.94, PCIe 0.00; 11.3 swaps/window
242:strata decode timing: 156 windows, avg T 3.85, 3.08 tokens/window, 90.07 ms/window = adapt wait 0.11 + verify 70.90 (GPU-reach wait 22.27 + per-layer host 9.03 [plan 2.60 actq 0.08 jobs 1.00 CPU 6.28] + stage 0.03) + commit/emit 1.39 + draft 17.65 + adapt join 0.00 + other 0.01; per layer-window: CPU experts 0.68 (0.80 entries), VRAM hits 33.82, PCIe 0.00; 7.6 swaps/window
248:strata generate: expert-helper: the prompt tier's channel (/mnt/srcds/Strata/run/trial-spill40-2.sock) closed after 270 prompt requests / 87819 prompt rows
```

### DIV-A1-AD0 (boot 2) — 15 matches

```
6:[strata] 2026-12-03 20:54:40 engine started: /mnt/srcds/Strata/run/castagna-ab-pin-20261203-fix1/rpcw-hip/strata --serve --gpu 0,1 ... --adapt-every 0 --layer-split 30 --expert-helper-socket /mnt/srcds/Strata/run/trial-spill40.sock --expert-helper-socket2 /mnt/srcds/Strata/run/trial-spill40-2.sock --expert-helper-timeout-ms 10000
31:strata generate: file tier (experts.bin): io prefetch stays off by default here: the page cache has room for 36% of the experts (it helps from 55%: 32 GB-class RAM, decode +20..34% measured); STRATA_IO_PREFETCH=1 turns it on anyway
54:expert-helper: two channels on /mnt/srcds/Strata/run/trial-spill40.sock + /mnt/srcds/Strata/run/trial-spill40-2.sock: the window tier (and the drafter lane) on the first, the prompt tier on the second - each channel fails on its own, the other keeps serving
74:strata serve: conversation cache: RAM ceiling 512 MiB (parked snapshots plus the retained K/V); a snapshot over it parks to disk only, and over it the least recently active conversations the disk tier published drop to disk (the active conversation is never dropped)
76:strata serve: conversation cache: disk tier ON at /home/srcds/strata-window-caches/DIV-A1-AD0 (direct I/O, budget 24576 MiB): generations=0 bytes=0 sidecars=0 orphan temps=0 orphan sidecars=0 corrupt=0 foreign=0
79:strata serve: adaptive overlap: off: not on a layer split
162:strata decode timing: 302 windows, avg T 3.62, 2.79 tokens/window, 88.90 ms/window = adapt wait 0.00 + verify 75.57 (GPU-reach wait 21.22 + per-layer host 10.76 [plan 2.54 actq 0.12 jobs 5.08 CPU 10.48] + stage 0.06) + commit/emit 1.35 + draft 11.96 + adapt join 0.00 + other 0.01; per layer-window: CPU experts 1.97 (2.89 entries), VRAM hits 29.53, PCIe 0.00; 0.0 swaps/window
171:strata decode timing: 302 windows, avg T 3.62, 2.79 tokens/window, 84.86 ms/window = adapt wait 0.00 + verify 70.73 (GPU-reach wait 21.21 + per-layer host 10.85 [plan 2.57 actq 0.12 jobs 0.25 CPU 10.50] + stage 0.02) + commit/emit 1.53 + draft 12.59 + adapt join 0.00 + other 0.01; per layer-window: CPU experts 1.97 (2.89 entries), VRAM hits 29.53, PCIe 0.00; 0.0 swaps/window
179:strata decode timing: 302 windows, avg T 3.62, 2.79 tokens/window, 84.18 ms/window = adapt wait 0.00 + verify 70.55 (GPU-reach wait 21.21 + per-layer host 10.65 [plan 2.53 actq 0.12 jobs 0.24 CPU 10.36] + stage 0.02) + commit/emit 1.30 + draft 12.31 + adapt join 0.00 + other 0.01; per layer-window: CPU experts 1.97 (2.89 entries), VRAM hits 29.53, PCIe 0.00; 0.0 swaps/window
187:strata decode timing: 302 windows, avg T 3.62, 2.79 tokens/window, 84.35 ms/window = adapt wait 0.00 + verify 70.73 (GPU-reach wait 21.17 + per-layer host 10.83 [plan 2.55 actq 0.12 jobs 0.25 CPU 10.52] + stage 0.02) + commit/emit 1.35 + draft 12.26 + adapt join 0.00 + other 0.01; per layer-window: CPU experts 1.97 (2.89 entries), VRAM hits 29.53, PCIe 0.00; 0.0 swaps/window
195:strata decode timing: 302 windows, avg T 3.62, 2.79 tokens/window, 89.78 ms/window = adapt wait 0.00 + verify 74.45 (GPU-reach wait 24.70 + per-layer host 11.07 [plan 2.61 actq 0.13 jobs 0.26 CPU 10.64] + stage 0.02) + commit/emit 1.35 + draft 13.96 + adapt join 0.00 + other 0.01; per layer-window: CPU experts 1.97 (2.89 entries), VRAM hits 29.53, PCIe 0.00; 0.0 swaps/window
203:strata decode timing: 302 windows, avg T 3.62, 2.79 tokens/window, 86.66 ms/window = adapt wait 0.00 + verify 71.75 (GPU-reach wait 21.19 + per-layer host 10.67 [plan 2.53 actq 0.13 jobs 0.25 CPU 10.39] + stage 0.02) + commit/emit 2.04 + draft 12.85 + adapt join 0.00 + other 0.01; per layer-window: CPU experts 1.97 (2.89 entries), VRAM hits 29.53, PCIe 0.00; 0.0 swaps/window
211:strata decode timing: 302 windows, avg T 3.62, 2.79 tokens/window, 84.16 ms/window = adapt wait 0.00 + verify 70.58 (GPU-reach wait 21.21 + per-layer host 10.68 [plan 2.53 actq 0.12 jobs 0.25 CPU 10.39] + stage 0.02) + commit/emit 1.31 + draft 12.26 + adapt join 0.00 + other 0.01; per layer-window: CPU experts 1.97 (2.89 entries), VRAM hits 29.53, PCIe 0.00; 0.0 swaps/window
219:strata decode timing: 302 windows, avg T 3.62, 2.79 tokens/window, 84.94 ms/window = adapt wait 0.00 + verify 70.68 (GPU-reach wait 21.19 + per-layer host 10.83 [plan 2.55 actq 0.13 jobs 0.26 CPU 10.54] + stage 0.02) + commit/emit 2.00 + draft 12.26 + adapt join 0.00 + other 0.01; per layer-window: CPU experts 1.97 (2.89 entries), VRAM hits 29.53, PCIe 0.00; 0.0 swaps/window
225:strata generate: expert-helper: the prompt tier's channel (/mnt/srcds/Strata/run/trial-spill40-2.sock) closed after 240 prompt requests / 61267 prompt rows
```

Note: boot 2's line 6 (the `engine started:` cmdline) is included because it
carries the `--adapt-every 0` flag that distinguishes the boot. Boot 1 carries
no `--adapt-every` flag, so its start line does not match. Line 6's long
`--native-dense-gguf`/`--ple-gguf`/`--dflash` path arguments were elided in the
quote above for readability; the flag of interest (`--adapt-every 0`) and the
`--expert-helper-*` sockets are shown verbatim. All other lines are verbatim.

---
Parent-transcription note: this file was transcribed verbatim by the parent from the
occupier lane's reported content after its write channel lost the file (the second
occupier session with this failure mode). Every load-bearing number was parent-reproduced
from the raw elogs before commit: 10 swaps/window lines in LG (none 0.0), all 8 at 0.0 in
AD0, --adapt-every 0 present in AD0's start line, CPU experts 0.87 present in LG.
