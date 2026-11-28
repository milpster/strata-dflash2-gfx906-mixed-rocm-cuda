#!/usr/bin/env python3
"""sep_clk_sampler.py - 1 Hz read-only clock/power/link sampler for card2 + card3.

Reuses the sampler pattern of
bench/results/2026-10-08-community-r9700-linux/harness/resource_sampler.py:8-18 (the same sysfs
path list, the same one-second thread, the same raw-value dict per sample, no clock or power
changes). It is a separate file, not an import, for two measured reasons:

  * that module samples ONE device whose BDF is the constant "0000:63:00.0"
    (harness/single_gpu.py:17) - the community R9700 box, not this one (card2 = 0000:04:00.0,
    card3 = 0000:09:00.0). Importing it would sample the wrong device.
  * this window needs the series of BOTH Radeons in one timeline, and a JSONL file the
    runbook can read without a helper library.

One line per sample on stdout and in --out:
  {"t": <unix_s>, "mono": <perf_counter>, "read_ms": <float>, "card2": {...}, "card3": {...}}
Each card dict is the resource_sampler value map: raw sysfs strings, unfiltered, plus
"pp_dpm_sclk_active" / "pp_dpm_mclk_active" (the level line the driver marks with '*') so the
idle/boost alternation the oracle's interpretation keys need is readable without parsing.

power1_average: the harness samples it, and this driver (amdgpu 6.x on gfx906) does not export
it - only power1_input (a running average in uW on this kernel, read the same way). Both paths
are listed and only the ones that exist are read (resource_sampler.py:20 does the same), so the
absence is recorded as an absence, not a zero.

Read-only: opens sysfs files for reading, writes only --out. Stops on SIGTERM/SIGINT or when
--stop-file appears (checked once a second).
"""
import argparse
import json
import pathlib
import signal
import sys
import threading
import time

CARDS = {"card2": "0000:04:00.0", "card3": "0000:09:00.0"}
NAMES = ("gpu_busy_percent", "mem_busy_percent", "current_link_speed", "current_link_width",
         "pp_dpm_sclk", "pp_dpm_mclk", "power_dpm_force_performance_level")
HWMON_NAMES = ("temp1_input", "temp2_input", "temp3_input", "freq1_input", "freq2_input",
               "power1_average", "power1_input", "fan1_input")


def active_line(text):
    for line in text.splitlines():
        if line.strip().endswith("*"):
            return line.strip().rstrip("*").strip()
    return None


def card_paths(card):
    device = pathlib.Path("/sys/bus/pci/devices") / CARDS[card]
    paths = {name: device / name for name in NAMES}
    for hwmon in (device / "hwmon").glob("hwmon*"):
        for name in HWMON_NAMES:
            paths[f"hwmon:{name}"] = hwmon / name
    return {k: p for k, p in paths.items() if p.exists()}


def sample_card(paths):
    values = {}
    for name, path in paths.items():
        try:
            values[name] = path.read_text().strip()
        except OSError as exc:
            values[name] = {"error": str(exc)}
    if isinstance(values.get("pp_dpm_sclk"), str):
        values["pp_dpm_sclk_active"] = active_line(values["pp_dpm_sclk"])
    if isinstance(values.get("pp_dpm_mclk"), str):
        values["pp_dpm_mclk_active"] = active_line(values["pp_dpm_mclk"])
    return values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="JSONL file, one sample per line (append)")
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between samples (1-2 Hz)")
    ap.add_argument("--stop-file", help="stop when this path exists (checked once a second)")
    ap.add_argument("--max-seconds", type=float, default=0, help="0 = run until stopped")
    args = ap.parse_args()

    paths = {card: card_paths(card) for card in CARDS}
    stop = threading.Event()

    def _term(*_):
        stop.set()

    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGINT, _term)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    begin_wall = time.time()
    n = 0
    with out.open("a", encoding="utf-8") as fh:
        while not stop.is_set():
            mono = time.perf_counter()
            values = {card: sample_card(paths[card]) for card in CARDS}
            line = json.dumps({"mono": round(mono, 3), "unix_s": round(time.time(), 3),
                               "read_ms": round((time.perf_counter() - mono) * 1000, 2),
                               **values}, sort_keys=True)
            fh.write(line + "\n")
            fh.flush()
            print(line, flush=True)
            n += 1
            if args.stop_file and pathlib.Path(args.stop_file).exists():
                break
            if args.max_seconds and time.time() - begin_wall >= args.max_seconds:
                break
            stop.wait(args.interval)
    print(json.dumps({"samples": n, "out": str(out), "note": "read-only sysfs, no clock changes"}),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
