# Per-leg decode timing — the 14 castagna arms, 2026-12-03

The LAST `strata decode timing:` line from each leg's engine log
(`bench/fault-va/out/castagna-ab-window-2026-12-03/logs/<LEG>-engine.log`, NUL-stripped).
This is the timing baseline the upcoming B0/F1/F2 gate leg is judged against.
All 14 legs ran the SAME binary fix1 (28c31860; the per-record engine_sha256 is decisive - the earlier three-binary claim was a grep -m1 artifact over appended rehearsal boot lines, see leg-boot-identity-2026-12-03.md REVISED); the
ms/window figures are last-line summaries, not full-run means (A1-r2/A2-r1/A4-r1/A5-r1/A6-r2
ended mid-decode on shorter generations — compare swaps/window and CPU experts first).

## Summary table

| leg | windows | tokens/window | ms/window | CPU experts (entries) | swaps/window |
|---|---|---|---|---|---|
| A0-r1 | 300 | 2.66 | 78.64 | 0.61 (0.71) | 6.2 |
| A0-r2 | 300 | 2.66 | 78.47 | 0.61 (0.71) | 6.2 |
| A1-r1 | 300 | 2.66 | 78.53 | 0.61 (0.71) | 6.2 |
| A1-r2 | 123 | 2.80 | 82.85 | 0.91 (1.14) | 11.1 |
| A2-r1 | 83 | 3.12 | 84.22 | 0.86 (0.98) | 9.0 |
| A2-r2 | 281 | 2.70 | 77.11 | 0.51 (0.57) | 4.7 |
| A3-r1 | 273 | 2.60 | 75.61 | 0.53 (0.60) | 5.5 |
| A3-r2 | 237 | 2.91 | 79.31 | 0.62 (0.71) | 6.2 |
| A4-r1 | 133 | 2.63 | 80.17 | 0.75 (0.88) | 8.4 |
| A4-r2 | 300 | 2.66 | 80.21 | 0.61 (0.71) | 6.2 |
| A5-r1 | 160 | 2.76 | 84.65 | 0.66 (0.77) | 7.1 |
| A5-r2 | 300 | 2.66 | 85.19 | 0.61 (0.71) | 6.2 |
| A6-r1 | 294 | 2.77 | 77.91 | 0.63 (0.72) | 6.7 |
| A6-r2 | 160 | 3.06 | 83.51 | 0.72 (0.84) | 7.9 |

Reading: the clean legs (A0-r1/r2, A1-r1, A4-r2, A5-r2 — counters identical, reply 0ea5d1a6)
all show the SAME profile: 2.66 tok/window, ~78-85 ms/window, CPU experts 0.61, 6.2 swaps/window.
The counter-drift legs deviate on the adapt axis: A1-r2 (7 keys) 11.1 swaps/window, CPU experts
0.91; A2-r1 9.0 swaps, 0.86; A4-r1 8.4 swaps, 0.75. Swap rate tracks the counter drift, not the
timing — consistent with the adapt path as the carrier.

## Verbatim lines

### A0-r1

```
strata decode timing: 300 windows, avg T 3.67, 2.66 tokens/window, 78.64 ms/window = adapt wait 0.10 + verify 64.39 (GPU-reach wait 21.03 + per-layer host 9.52 [plan 2.30 actq 0.06 jobs 3.90 CPU 5.82] + stage 0.04) + commit/emit 1.09 + draft 13.05 + adapt join 0.00 + other 0.00; per layer-window: CPU experts 0.61 (0.71 entries), VRAM hits 32.20, PCIe 0.00; 6.2 swaps/window
```

### A0-r2

```
strata decode timing: 300 windows, avg T 3.67, 2.66 tokens/window, 78.47 ms/window = adapt wait 0.10 + verify 64.43 (GPU-reach wait 21.01 + per-layer host 9.49 [plan 2.31 actq 0.07 jobs 3.98 CPU 5.76] + stage 0.05) + commit/emit 1.14 + draft 12.79 + adapt join 0.00 + other 0.00; per layer-window: CPU experts 0.61 (0.71 entries), VRAM hits 32.20, PCIe 0.00; 6.2 swaps/window
```

### A1-r1

```
strata decode timing: 300 windows, avg T 3.67, 2.66 tokens/window, 78.53 ms/window = adapt wait 0.10 + verify 64.45 (GPU-reach wait 21.01 + per-layer host 9.56 [plan 2.29 actq 0.07 jobs 3.99 CPU 5.83] + stage 0.05) + commit/emit 1.13 + draft 12.85 + adapt join 0.00 + other 0.00; per layer-window: CPU experts 0.61 (0.71 entries), VRAM hits 32.20, PCIe 0.00; 6.2 swaps/window
```

### A1-r2

```
strata decode timing: 123 windows, avg T 3.68, 2.80 tokens/window, 82.85 ms/window = adapt wait 0.10 + verify 66.04 (GPU-reach wait 20.86 + per-layer host 11.21 [plan 2.31 actq 0.08 jobs 4.93 CPU 6.48] + stage 0.06) + commit/emit 1.13 + draft 15.58 + adapt join 0.00 + other 0.00; per layer-window: CPU experts 0.91 (1.14 entries), VRAM hits 31.95, PCIe 0.00; 11.1 swaps/window
```

### A2-r1

```
strata decode timing: 83 windows, avg T 4.00, 3.12 tokens/window, 84.22 ms/window = adapt wait 0.10 + verify 68.57 (GPU-reach wait 22.61 + per-layer host 9.51 [plan 2.62 actq 0.08 jobs 3.75 CPU 6.63] + stage 0.06) + commit/emit 1.17 + draft 14.38 + adapt join 0.00 + other 0.00; per layer-window: CPU experts 0.86 (0.98 entries), VRAM hits 34.84, PCIe 0.00; 9.0 swaps/window
```

### A2-r2

```
strata decode timing: 281 windows, avg T 3.68, 2.70 tokens/window, 77.11 ms/window = adapt wait 0.11 + verify 64.10 (GPU-reach wait 21.86 + per-layer host 8.30 [plan 2.28 actq 0.06 jobs 2.60 CPU 5.46] + stage 0.04) + commit/emit 1.16 + draft 11.74 + adapt join 0.00 + other 0.00; per layer-window: CPU experts 0.51 (0.57 entries), VRAM hits 32.62, PCIe 0.00; 4.7 swaps/window
```

### A3-r1

```
strata decode timing: 273 windows, avg T 3.49, 2.60 tokens/window, 75.61 ms/window = adapt wait 0.11 + verify 62.09 (GPU-reach wait 20.88 + per-layer host 7.93 [plan 2.18 actq 0.06 jobs 2.53 CPU 5.46] + stage 0.04) + commit/emit 1.09 + draft 12.32 + adapt join 0.00 + other 0.00; per layer-window: CPU experts 0.53 (0.60 entries), VRAM hits 30.81, PCIe 0.00; 5.5 swaps/window
```

### A3-r2

```
strata decode timing: 237 windows, avg T 3.73, 2.91 tokens/window, 79.31 ms/window = adapt wait 0.11 + verify 65.11 (GPU-reach wait 21.64 + per-layer host 8.98 [plan 2.33 actq 0.07 jobs 3.44 CPU 5.77] + stage 0.05) + commit/emit 1.12 + draft 12.97 + adapt join 0.00 + other 0.00; per layer-window: CPU experts 0.62 (0.71 entries), VRAM hits 32.83, PCIe 0.00; 6.2 swaps/window
```

### A4-r1

```
strata decode timing: 133 windows, avg T 3.48, 2.63 tokens/window, 80.17 ms/window = adapt wait 0.10 + verify 65.00 (GPU-reach wait 20.96 + per-layer host 10.20 [plan 2.20 actq 0.07 jobs 4.06 CPU 6.08] + stage 0.05) + commit/emit 1.06 + draft 14.00 + adapt join 0.00 + other 0.00; per layer-window: CPU experts 0.75 (0.88 entries), VRAM hits 30.19, PCIe 0.00; 8.4 swaps/window
```

### A4-r2

```
strata decode timing: 300 windows, avg T 3.67, 2.66 tokens/window, 80.21 ms/window = adapt wait 0.10 + verify 66.25 (GPU-reach wait 21.80 + per-layer host 9.50 [plan 2.31 actq 0.07 jobs 4.00 CPU 5.82] + stage 0.05) + commit/emit 1.10 + draft 12.75 + adapt join 0.00 + other 0.00; per layer-window: CPU experts 0.61 (0.71 entries), VRAM hits 32.20, PCIe 0.00; 6.2 swaps/window
```

### A5-r1

```
strata decode timing: 160 windows, avg T 3.56, 2.76 tokens/window, 84.65 ms/window = adapt wait 0.11 + verify 70.24 (GPU-reach wait 23.63 + per-layer host 10.40 [plan 2.22 actq 0.07 jobs 4.39 CPU 5.79] + stage 0.04) + commit/emit 1.09 + draft 13.20 + adapt join 0.00 + other 0.00; per layer-window: CPU experts 0.66 (0.77 entries), VRAM hits 31.27, PCIe 0.00; 7.1 swaps/window
```

### A5-r2

```
strata decode timing: 300 windows, avg T 3.67, 2.66 tokens/window, 85.19 ms/window = adapt wait 0.10 + verify 71.10 (GPU-reach wait 24.14 + per-layer host 9.66 [plan 2.35 actq 0.07 jobs 4.06 CPU 5.90] + stage 0.05) + commit/emit 1.12 + draft 12.87 + adapt join 0.00 + other 0.00; per layer-window: CPU experts 0.61 (0.71 entries), VRAM hits 32.20, PCIe 0.00; 6.2 swaps/window
```

### A6-r1

```
strata decode timing: 294 windows, avg T 3.68, 2.77 tokens/window, 77.91 ms/window = adapt wait 0.11 + verify 63.65 (GPU-reach wait 20.92 + per-layer host 8.94 [plan 2.36 actq 0.07 jobs 3.34 CPU 5.86] + stage 0.05) + commit/emit 1.15 + draft 13.00 + adapt join 0.00 + other 0.00; per layer-window: CPU experts 0.63 (0.72 entries), VRAM hits 32.44, PCIe 0.00; 6.7 swaps/window
```

### A6-r2

```
strata decode timing: 160 windows, avg T 4.01, 3.06 tokens/window, 83.51 ms/window = adapt wait 0.11 + verify 67.74 (GPU-reach wait 21.88 + per-layer host 10.32 [plan 2.59 actq 0.08 jobs 4.70 CPU 6.27] + stage 0.05) + commit/emit 1.22 + draft 14.43 + adapt join 0.00 + other 0.00; per layer-window: CPU experts 0.72 (0.84 entries), VRAM hits 35.26, PCIe 0.00; 7.9 swaps/window
```


---
Provenance: extracted by the parent (the occupier session dispatched for this task could not
transcribe its own reads — its read results never reached its context; session abandoned).
The 14 lines above were pulled with `tr -d '\0' < LOG | grep 'strata decode timing:' | tail -1`
per leg and are byte-verbatim.
