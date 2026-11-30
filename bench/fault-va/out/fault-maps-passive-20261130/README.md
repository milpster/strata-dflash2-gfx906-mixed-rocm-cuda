# passive fault sampler - how to use it

Observes the LIVE prod engine from the outside and names the memory region a GPU fault hits.
It never starts, stops or restarts anything: no boots, no :8009 traffic, no GPU work.

Script: bench/fault-va/fault_maps_probe_passive.py
Output: bench/fault-va/out/fault-maps-passive-20261130/

## Start

    bench/fault-va/fault_maps_probe_passive.py --start

Prints the sampler pid and detaches. It writes:

| file | what it is |
|---|---|
| sampler.pid | the sampler's own pid (this is the stop handle) |
| sampler.out | the sampler's live log (attach lines, flushes, captures) |
| sampler.log | a compact index: ATTACH / FLUSH / GENJUMP / CAPTURE / DETACHED, rotated at 4 MB |
| samples.log | one line per flush: pid, generation, VMA count, VmRSS/VmHWM, largest anon VMAs; rotated at 16 MB |
| last.maps.gz | the most recent full /proc/<engine>/maps snapshot |
| capture-<timestamp>.md | written when a fault is caught (see below) |
| ring-<timestamp>.json.gz | the last 60 pre-fault snapshots, for re-classifying a different address |

## Stop

    kill $(cat bench/fault-va/out/fault-maps-passive-20261130/sampler.pid)

SIGTERM: finishes the current sample, flushes, removes the pidfile, exits 0.

## What it does

* finds the engine pid from run/prod-swift15-f16kv-mixed-supervisor.json (engine_pid, validated
  against its /proc/<pid>/cmdline) and falls back to a cmdline scan for the rpcw-hip strata binary
  with --serve. The scan matches a binary path and a flag, never a text pattern, so the sampler can
  never match itself (the pgrep -f self-kill that has bitten this box four times).
* samples /proc/<engine>/maps every 0.5 s into an in-memory ring and flushes to disk every 5 s, so
  a fault that kills the engine in milliseconds still leaves a pre-fault snapshot behind.
* watches the engine's stderr elog (null bytes stripped) for
  "Memory access fault by GPU node-N ... on address 0x..." and, secondarily, the supervisor's
  generation counter for a jump. The kernel journal is not readable without root, so it is not used.
* on a fault: freezes the ring, classifies the faulting address against the snapshots taken BEFORE
  the fault, writes capture-<timestamp>.md, then re-attaches to the supervisor's next engine pid.
  One run can catch faults across several generations.

## What the classification means

| outcome | meaning | what it points at |
|---|---|---|
| inside a STABLE VMA | the address is in one VMA in every pre-fault snapshot, same range and backing | the page exists the whole time and the GPU still faulted: the device view or the registration is wrong (a userptr or host-register mapping never established, or invalidated) |
| inside an APPEARING / DISAPPEARING VMA | the address is in some snapshots but not the pre-fault one, or the containing VMA changed range/backing | a buffer was freed or remapped under a queued copy: the read-after-unmap class |
| inside NO SAMPLED VMA | no snapshot contains the address | an overrun past the end of a buffer, or a range this process never mapped |

The capture also records the VMA's range, size, perms, path and file offset, the address offset
inside it, the largest anonymous VMAs at the time (the stager ring should show up there), and the
smaps residency of the containing VMA when the engine is still alive.

## Disk

/mnt is at 98 percent. Every writer is capped: samples.log and sampler.log rotate at 16 MB and 4 MB
(one previous kept), last.maps.gz is a single file, and a capture keeps only the last 60 snapshots.
The sampler warns when free space drops under 512 MiB (--min-free-mb) but keeps sampling.

## Not a fault detector for everything

A generation jump with no fault line in the read window is still captured, marked "no address to
classify": the fault may have been written before this run attached, or the engine died for another
reason. Those captures are evidence too, just weaker.
