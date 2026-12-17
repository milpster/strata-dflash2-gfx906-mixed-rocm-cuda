"""In-memory backup evidence and restore routing fixtures. No filesystem operations."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import chain

from warm_repeat import FixtureError, require


@dataclass(frozen=True)
class SourceFile:
    device: int
    inode: int
    mtime_ns: int
    ctime_ns: int
    data: bytes


@dataclass(frozen=True)
class Binding:
    challenge: str
    generation: int
    supervisor_pid: int
    supervisor_start_ticks: int
    source_id: str
    destination_id: str
    writer_fence_id: str
    expires_at: int


@dataclass(frozen=True)
class Receipt:
    binding: Binding
    inventory: tuple[str, ...]
    manifest_sha256: str


@dataclass(frozen=True)
class Sync:
    kind: str
    path: str
    ok: bool


@dataclass(frozen=True)
class BackupEvidence:
    source_before: dict[str, SourceFile]
    source_after: dict[str, SourceFile]
    reopened_archive: dict[str, bytes]
    sync_trace: tuple[Sync, ...]
    receipt: Receipt


MANIFEST = "MANIFEST.json"


def validated_inventory(inventory: tuple[str, ...]) -> tuple[str, ...]:
    require(bool(inventory), "source inventory is empty")
    for name in inventory:
        require(isinstance(name, str) and all(part not in ("", ".", "..", MANIFEST)
                                               for part in name.split("/"))
                and "\x00" not in name and "\\" not in name,
                "inventory paths must be canonical and relative")
    names = sorted(inventory)
    require(len(set(names)) == len(names), "duplicate source inventory entry")
    for name in names:
        require(not any(other.startswith(name + "/") for other in names),
                "inventory contains both a file and its descendant")
    return tuple(names)


def manifest_bytes(binding: Binding, names: tuple[str, ...], sources: dict[str, SourceFile]) -> bytes:
    rows = []
    for name in names:
        file = sources[name]
        rows.append({"path": name, "device": file.device, "inode": file.inode,
                     "mtime_ns": file.mtime_ns, "ctime_ns": file.ctime_ns, "size": len(file.data),
                     "sha256": sha256(file.data).hexdigest()})
    return json.dumps({"binding": asdict(binding), "files": rows}, sort_keys=True,
                      separators=(",", ":")).encode("utf-8") + b"\n"


def expected_sync(names: tuple[str, ...]) -> tuple[Sync, ...]:
    directories = set()
    for name in names:
        parts = name.split("/")
        directories.update("/".join(parts[:n]) for n in range(1, len(parts)))
    ordered_dirs = sorted(directories, key=lambda name: (-len(name.split("/")), name))
    return tuple(chain((Sync("file", path, True) for path in (*names, MANIFEST)),
                       (Sync("directory", path, True) for path in (*ordered_dirs, ".", ".."))))


def validate_backup(binding: Binding, inventory: tuple[str, ...],
                    evidence: BackupEvidence, now: int) -> Receipt:
    """Validate mock data and ordered sync results against the independently expected binding."""
    names = validated_inventory(inventory)
    receipt = evidence.receipt
    source_before, source_after = evidence.source_before, evidence.source_after
    reopened_archive, sync_trace = evidence.reopened_archive, evidence.sync_trace
    require(all(isinstance(value, str) and bool(value) for value in (
        binding.challenge, binding.source_id, binding.destination_id, binding.writer_fence_id))
        and binding.source_id != binding.destination_id
        and all(type(value) is int and value > 0 for value in (
            binding.generation, binding.supervisor_pid, binding.supervisor_start_ticks)),
        "invalid backup binding")
    require(receipt.binding == binding and receipt.inventory == names,
            "receipt bound to a different backup, source set, generation or writer fence")
    require(type(now) is int and type(binding.expires_at) is int and 0 <= now < binding.expires_at,
            "stale receipt")
    require(set(source_before) == set(source_after) == set(names),
            "source set does not match the agreed inventory")
    require(source_before == source_after, "source bytes or identity changed")
    require(set(reopened_archive) == {*names, MANIFEST}, "reopened archive inventory differs")
    for name in names:
        require(reopened_archive[name] == source_after[name].data, f"backup bytes changed: {name}")
    manifest = manifest_bytes(binding, names, source_after)
    require(reopened_archive[MANIFEST] == manifest, "reopened manifest changed")
    require(receipt.manifest_sha256 == sha256(manifest).hexdigest(), "receipt manifest hash differs")
    require(all(step.ok is True for step in sync_trace) and sync_trace == expected_sync(names),
            "sync failed, was omitted, or was out of order")
    return receipt


def simulate_restore_route(binding: Binding, inventory: tuple[str, ...],
                           evidence: BackupEvidence, now: int,
                           failure: str | None = None) -> tuple[str, ...]:
    """Exercise a mock recovery obligation, including a partially completed stop."""
    require(failure in (None, "stop", "replay"), "unknown mock failure point")
    events = ["pre-stop"]
    restore_needed = False
    try:
        validate_backup(binding, inventory, evidence, now)
        for stage in ("stop", "replay"):
            if stage == "stop":
                restore_needed = True
            events.append(stage)
            if stage == failure:
                raise FixtureError(stage)
    except FixtureError as exc:
        events.append(f"failed:{exc}")
    finally:
        if restore_needed:
            events.append("restore")
    return tuple(events)
