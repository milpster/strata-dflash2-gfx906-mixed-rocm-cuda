"""Compare three synthetic request records from one cache-off T=2 engine."""

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from itertools import zip_longest


class FixtureError(ValueError):
    """The supplied evidence cannot establish a valid result."""


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise FixtureError(reason)


@dataclass(frozen=True)
class Pins:
    engine_sha256: str = "d995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2"
    adapter_sha256: str = "021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602"
    loop_passes: int = 2
    quantization: str = "UD-IQ3_XXS"
    pack: str = "iq3xxs-ud"
    kv: str = "int8"
    prompt_cache: int = 0
    conversation_cache_mib: int = 0
    disk_cache_dir: str | None = None
    pool_scan_resist: int = 0
    prefill_atomics: str = "not_allowed"
    simt: bool = False
    tuning: bool = False
    wave64: bool = False


PINS = Pins()


@dataclass(frozen=True)
class Engine:
    pid: int
    start_ticks: int
    pins: Pins


@dataclass(frozen=True)
class Capture:
    role: str
    request: bytes
    started: int
    ended: int
    before: Engine
    after: Engine
    http_status: int
    prompt_tokens: int
    api_reused: int
    engine_reused: int
    engine_read: int
    finish: str
    offset_before: int
    offset_after: int
    completion_tokens: int
    raw_sha256: str


@dataclass(frozen=True)
class CapturedIDs:
    ids: tuple[int, ...]
    begin: int
    end: int
    raw_sha256: str
    finish: str

    @property
    def count(self) -> int:
        return len(self.ids)


@dataclass(frozen=True)
class Difference:
    index: int
    left: int | None
    right: int | None


@dataclass(frozen=True)
class Comparison:
    request_sha256: str
    warmup: CapturedIDs
    left: CapturedIDs
    right: CapturedIDs
    first_difference: Difference | None

    @property
    def matches(self) -> bool:
        return self.first_difference is None and self.left.finish == self.right.finish


def unique_object(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate request key: {key}")
        result[key] = value
    return result


def validate_request(request: bytes) -> int:
    try:
        body = json.loads(request.decode("utf-8"), object_pairs_hook=unique_object)
        json.dumps(body, allow_nan=False)
    except (UnicodeError, ValueError) as exc:
        raise FixtureError(f"invalid request JSON: {exc}") from exc
    require(isinstance(body, dict), "request must be an object")
    temperature = body.get("temperature")
    require(type(temperature) in (int, float) and temperature == 0, "temperature must be zero")
    require(type(body.get("seed")) is int, "missing integer seed")
    require(body.get("stream") is False, "request must be non-streaming")
    thinking = body.get("chat_template_kwargs")
    require(isinstance(thinking, dict) and thinking.get("enable_thinking") is False,
            "thinking must be disabled")
    messages = body.get("messages")
    require(type(body.get("max_tokens")) is int and body["max_tokens"] > 0
            and isinstance(body.get("model"), str) and bool(body["model"])
            and isinstance(messages, list) and bool(messages), "missing model, prompt or output cap")
    return body["max_tokens"]


TOKEN_LINE = re.compile(rb"T (0|[1-9][0-9]{0,9})\n")


def read_capture(log: bytes, record: Capture, next_offset: int) -> CapturedIDs:
    begin, end = record.offset_before, record.offset_after
    require(type(begin) is int and type(end) is int and begin == next_offset
            and begin < end <= len(log), f"invalid token boundaries: {record.role}")
    raw = log[begin:end]
    ids = []
    for line in raw.splitlines(keepends=True):
        match = TOKEN_LINE.fullmatch(line)
        if match is None:
            raise FixtureError(f"malformed or truncated raw token line: {record.role}")
        ids.append(int(match[1]))
    require(type(record.completion_tokens) is int and len(ids) == record.completion_tokens,
            f"completion count mismatch: {record.role}")
    digest = sha256(raw).hexdigest()
    require(digest == record.raw_sha256, f"raw token hash mismatch: {record.role}")
    require(record.finish in ("stop", "length"), f"missing or invalid finish: {record.role}")
    return CapturedIDs(tuple(ids), begin, end, digest, record.finish)


def compare_replay(expected_request: bytes, expected_prompt_tokens: int,
                   records: tuple[Capture, ...], log: bytes) -> Comparison:
    """Validate the warm-up and two ordered requests before comparing their raw IDs."""
    max_tokens = validate_request(expected_request)
    require(type(expected_prompt_tokens) is int and expected_prompt_tokens > 0,
            "invalid expected prompt count")
    require(tuple(record.role for record in records) == ("warmup", "repeat1", "repeat2"),
            "expected one warm-up and two serial repeats")
    engine = records[0].before
    require(type(engine.pid) is int and engine.pid > 0 and type(engine.start_ticks) is int
            and engine.start_ticks > 0, "invalid engine identity")
    require(engine.pins == PINS, "wrong T=2, model, routing or cache-off pins")
    captures = []
    next_offset = 0
    previous_end = engine.start_ticks
    for record in records:
        require(record.before == record.after == engine,
                f"engine identity or pins changed: {record.role}")
        require(type(record.started) is int and type(record.ended) is int
                and previous_end <= record.started < record.ended,
                f"requests are not serial: {record.role}")
        require(record.request == expected_request, f"request bytes differ: {record.role}")
        require(record.http_status == 200, f"unsuccessful request: {record.role}")
        usage = (record.prompt_tokens, record.engine_read, record.api_reused, record.engine_reused)
        require(all(type(value) is int for value in usage)
                and usage == (expected_prompt_tokens, expected_prompt_tokens, 0, 0),
                f"missing or unequal full-read/zero-reuse evidence: {record.role}")
        capture = read_capture(log, record, next_offset)
        require(capture.count <= max_tokens, f"completion count exceeds max_tokens: {record.role}")
        require(capture.finish != "length" or capture.count == max_tokens,
                f"length finish requires max_tokens: {record.role}")
        captures.append(capture)
        next_offset, previous_end = capture.end, record.ended
    require(next_offset == len(log), "unassigned token log bytes")
    warmup, left, right = captures
    difference = next((Difference(i, a, b) for i, (a, b) in
                       enumerate(zip_longest(left.ids, right.ids), start=1) if a != b), None)
    return Comparison(sha256(expected_request).hexdigest(), warmup, left, right, difference)
