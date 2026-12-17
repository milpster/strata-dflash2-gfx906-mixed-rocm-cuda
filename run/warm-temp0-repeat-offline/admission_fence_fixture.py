"""In-memory admission fence for a future pinned solo serving wrapper.

Calls are serialized by the fixture scheduler. A real wrapper must serialize its
admission transitions, route every writer through the fence, and independently
observe process identity, terminal events, and the complete recovery inventory.
"""

from dataclasses import dataclass

from backup_fixture import Binding, Receipt, validate_backup
from warm_repeat import require


@dataclass(frozen=True)
class ServingIdentity:
    generation: int
    supervisor_pid: int
    supervisor_start_ticks: int
    engine_pid: int
    engine_start_ticks: int


@dataclass(frozen=True)
class Writer:
    serial: int
    kind: str
    identity: ServingIdentity


@dataclass(frozen=True)
class Terminal:
    writer: Writer
    identity: ServingIdentity
    done: bool
    cancelled: bool


@dataclass(frozen=True)
class Fence:
    binding: Binding
    drain_deadline: int


class AdmissionFence:
    def __init__(self, instance_id, clock, identity, health):
        require(isinstance(instance_id, str) and bool(instance_id), "missing fixture instance ID")
        self._instance_id = instance_id
        self._clock = clock
        self._identity = identity
        self._health = health
        self._owner = identity()
        require(all(type(value) is int and value > 0 for value in (
            self._owner.generation, self._owner.supervisor_pid, self._owner.supervisor_start_ticks,
            self._owner.engine_pid, self._owner.engine_start_ticks,
        )), "invalid serving identity")
        self._writers: dict[int, Writer] = {}
        self._next_writer = 0
        self._fence: Fence | None = None
        self._epoch = 0
        self._timed_out = False
        self._replaced = False
        self._collecting = False
        self._receipt: Receipt | None = None

    def health(self):
        """Read-only health remains available while admission is closed."""
        return self._health()

    def _check_identity(self) -> None:
        if self._identity() != self._owner:
            self._replaced = True
            self._receipt = None
        require(not self._replaced, "serving identity changed")

    def admit(self, kind: str) -> Writer:
        self._check_identity()
        require(self._fence is None, "writer admission is fenced")
        require(kind in ("solo", "settings", "config", "control"), "unknown writer kind")
        self._next_writer += 1
        writer = Writer(self._next_writer, kind, self._owner)
        self._writers[writer.serial] = writer
        return writer

    def require_writer(self, writer: Writer | None, *, kind: str | None = None) -> None:
        """Check the exact live admission minted by this gate, including while draining."""
        self._check_identity()
        require(isinstance(writer, Writer) and self._writers.get(writer.serial) is writer
                and (kind is None or writer.kind == kind), "no matching live writer admission")

    def finish(self, writer: Writer, terminal: Terminal | None = None) -> None:
        self.require_writer(writer)
        if writer.kind == "solo":
            require(terminal is not None and terminal.writer is writer
                    and terminal.identity == writer.identity and terminal.done is True
                    and terminal.cancelled is False, "missing or misattributed solo terminal event")
        else:
            require(terminal is None, "engine terminal supplied for another writer kind")
        if self._fence is not None and self._clock() >= self._fence.drain_deadline:
            self._timed_out = True
        del self._writers[writer.serial]

    def close(self, *, challenge: str, source_id: str, destination_id: str,
              drain_deadline: int, expires_at: int) -> Fence:
        self._check_identity()
        require(self._fence is None, "writer admission is already fenced")
        now = self._clock()
        require(all(type(tick) is int for tick in (now, drain_deadline, expires_at))
                and 0 <= now < drain_deadline <= expires_at, "invalid fence deadlines")
        self._epoch += 1
        binding = Binding(challenge, self._owner.generation, self._owner.supervisor_pid,
                          self._owner.supervisor_start_ticks, source_id, destination_id,
                          f"{self._instance_id}:{self._epoch}", expires_at)
        self._timed_out = False
        self._fence = Fence(binding, drain_deadline)
        return self._fence

    def reopen(self, fence: Fence) -> None:
        require(fence is self._fence, "fence is no longer active")
        self._receipt = None
        self._fence = None

    def _ready_at(self, fence: Fence) -> int:
        require(fence is self._fence, "fence is no longer active")
        self._check_identity()
        now = self._clock()
        if self._writers and now >= fence.drain_deadline:
            self._timed_out = True
        require(not self._timed_out, "writer drain timed out")
        if now >= fence.binding.expires_at:
            self._receipt = None
            require(False, "fence expired")
        require(not self._writers, "admitted writers are still active")
        return now

    def capture(self, fence: Fence, inventory: tuple[str, ...], collect) -> Receipt:
        """Validate one capture using the independently required inventory.

        Required ring names come from committed session references, even if their
        files are missing. They must not be inferred from the files collected.
        """
        self._ready_at(fence)
        require(not self._collecting and self._receipt is None, "backup capture already active or complete")
        self._collecting = True
        try:
            evidence = collect(fence.binding)
            now = self._ready_at(fence)
            receipt = validate_backup(fence.binding, inventory, evidence, now)
            self._ready_at(fence)
            self._receipt = receipt
            return receipt
        finally:
            self._collecting = False

    def check_receipt(self, fence: Fence, receipt: Receipt) -> None:
        """Inspect fixture validity only; this does not authorize a stop transition."""
        self._ready_at(fence)
        require(self._receipt is not None and receipt == self._receipt, "no matching validated receipt")
