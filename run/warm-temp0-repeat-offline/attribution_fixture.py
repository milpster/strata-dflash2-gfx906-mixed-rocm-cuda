"""Map synthetic, pre-attributed solo replay evidence to warm_repeat records.

The caller supplies exclusive log streams for one replay, observed line offsets,
request labels, effective cap and engine pass count, plus an independent pre-send
attempt ledger that records every send whether or not it left a receipt. These are
fixture evidence, not claims inferred from the untagged native logs. All times are supplied ticks
on one monotonic scale; this module does not wait or read a clock.
"""

import json
import re
from dataclasses import dataclass
from hashlib import sha256

from warm_repeat import Capture, Engine, FixtureError, compare_replay, require, unique_object, validate_request


@dataclass(frozen=True)
class Extent:
    begin: int
    end: int


@dataclass(frozen=True)
class LineObservation:
    request_id: str
    offset: int
    seen_at: int


@dataclass(frozen=True)
class Attempt:
    nonce: str
    engine: Engine
    ordinal: int
    disposition: str


@dataclass(frozen=True)
class RequestEvidence:
    role: str
    request_id: str
    nonce: str
    request: bytes
    started: int
    response_at: int
    closed_at: int
    before: Engine
    after: Engine
    http_status: int
    response: bytes
    effective_cap: int
    engine_passes: int
    tokens: Extent
    server: Extent
    engine: Extent
    done: LineObservation
    summary: LineObservation


@dataclass(frozen=True)
class ReplayLogs:
    tokens: bytes
    server: bytes
    engine: bytes


DISPOSITIONS = ("ok", "errored", "ambiguous")
DONE_PREFIX = b"[strata] done:"
DONE = re.compile(
    rb"\[strata\] done: ([0-9]+) tokens in [0-9]+ s "
    rb"\((?:no speed|[0-9]+\.[0-9]+ tok/s)\) \(([a-z_]+), cancel=(True|False)\)"
    rb"(?:, expert cache [^\r\n]+)?(?: helper=[^\r\n]+)?\n"
)
SUMMARY_PREFIX = b"strata serve: prompt "
SUMMARY = re.compile(
    rb"strata serve: prompt ([0-9]+) tokens = ([0-9]+) reused \+ ([0-9]+) read "
    rb"in [0-9]+ ms \([0-9]+\.[0-9]+ tok/s\), ([0-9]+) generated "
    rb"in [0-9]+ ms \([0-9]+\.[0-9]+ tok/s\), drafts accepted [0-9]+ of [0-9]+, "
    rb"[0-9]+ checkpoints(?: helper=[^\r\n]+)?\n"
)


def _slice(log: bytes, extent: Extent, next_offset: int, name: str) -> bytes:
    begin, end = extent.begin, extent.end
    require(type(begin) is int and type(end) is int and begin == next_offset
            and begin < end <= len(log), f"invalid {name} boundaries")
    require((begin == 0 or log[begin - 1:begin] == b"\n") and log[end - 1:end] == b"\n",
            f"partial {name} line at boundary")
    return log[begin:end]


def _line(data: bytes, begin: int, prefix: bytes, pattern: re.Pattern,
          observation: LineObservation, evidence: RequestEvidence, name: str) -> re.Match:
    candidates = []
    offset = begin
    for body in data[:-1].split(b"\n"):
        if body.startswith(prefix):
            candidates.append((offset, body + b"\n"))
        offset += len(body) + 1
    require(len(candidates) == 1, f"expected one {name}: {evidence.role}")
    line_offset, raw = candidates[0]
    require(observation.request_id == evidence.request_id
            and type(observation.offset) is int and observation.offset == line_offset,
            f"misattributed {name}: {evidence.role}")
    require(type(observation.seen_at) is int
            and evidence.started <= observation.seen_at <= evidence.closed_at,
            f"{name} observed outside request: {evidence.role}")
    match = pattern.fullmatch(raw)
    if match is None:
        raise FixtureError(f"invalid or cancelled {name}: {evidence.role}")
    return match


def _usage(response: bytes) -> tuple[str, int, int, int]:
    try:
        body = json.loads(response.decode("utf-8"), object_pairs_hook=unique_object)
        choices = body["choices"]
        require(isinstance(choices, list) and len(choices) == 1, "expected one HTTP choice")
        choice = choices[0]
        require(type(choice["index"]) is int and choice["index"] == 0, "wrong HTTP choice index")
        finish = choice["finish_reason"]
        usage = body["usage"]
        prompt = usage["prompt_tokens"]
        count = usage["completion_tokens"]
        reused = usage["prompt_tokens_details"]["cached_tokens"]
    except (TypeError, KeyError, ValueError) as exc:
        raise FixtureError(f"invalid HTTP response or missing explicit usage: {exc}") from exc
    require(finish in ("stop", "length"), "invalid HTTP finish")
    require(type(prompt) is int and prompt > 0 and type(count) is int and count > 0
            and type(reused) is int and reused == 0, "invalid HTTP counts or nonzero reuse")
    return finish, prompt, count, reused


def _pre_send_attempt(evidence: RequestEvidence, attempts: tuple[Attempt, ...]) -> Attempt:
    """Return the one recorded send for this request, or refuse the attribution."""
    ledger = tuple(a for a in attempts if a.nonce == evidence.nonce)
    require(ledger, f"no pre-send attempt: {evidence.role}")
    require(len(ledger) == 1, f"more than one pre-send attempt: {evidence.role}")
    attempt = ledger[0]
    require(attempt.engine == evidence.before == evidence.after,
            f"attempt engine identity or pins changed: {evidence.role}")
    require(type(attempt.ordinal) is int, f"pre-send attempt ordinal is not an exact int: {evidence.role}")
    require(attempt.ordinal == 1, f"pre-send attempt ordinals are not contiguous: {evidence.role}")
    require(attempt.disposition in DISPOSITIONS, f"unknown attempt disposition: {evidence.role}")
    require(attempt.disposition == "ok",
            f"attempt ledger does not show one unambiguous successful attempt: {evidence.role}")
    return attempt


def attribute_replay(expected_request: bytes, expected_prompt_tokens: int,
                     requests: tuple[RequestEvidence, ...], logs: ReplayLogs,
                     *, summary_wait_ticks: int,
                     attempts: tuple[Attempt, ...]) -> tuple[Capture, ...]:
    """Return existing records only if a complete synthetic serial replay validates."""
    cap = validate_request(expected_request)
    body = json.loads(expected_request)
    require(body["seed"] > 0 and "max_completion_tokens" not in body,
            "expected a positive seed and only max_tokens")
    require(type(summary_wait_ticks) is int and summary_wait_ticks >= 0, "invalid summary wait bound")
    require(type(attempts) is tuple and all(isinstance(a, Attempt) for a in attempts),
            "attempts must be a tuple of Attempt")
    records = []
    request_ids = set()
    nonces = set()
    for evidence in requests:
        require(isinstance(evidence.nonce, str) and evidence.nonce and evidence.nonce not in nonces,
                "missing or repeated request nonce")
        nonces.add(evidence.nonce)
    require(all(isinstance(a.nonce, str) and a.nonce and a.nonce in nonces for a in attempts),
            "unclaimed pre-send attempt ledger entry")
    token_offset = server_offset = engine_offset = 0
    for evidence in requests:
        require(isinstance(evidence.request_id, str) and evidence.request_id
                and evidence.request_id not in request_ids, "missing or repeated request ID")
        request_ids.add(evidence.request_id)
        require(all(type(tick) is int for tick in (evidence.started, evidence.response_at, evidence.closed_at))
                and evidence.started < evidence.response_at <= evidence.closed_at,
                f"invalid response or close boundary: {evidence.role}")
        require(not records or records[-1].ended <= evidence.started,
                f"advanced before closing previous request: {evidence.role}")
        require(type(evidence.http_status) is int and evidence.http_status == 200,
                f"unsuccessful HTTP response: {evidence.role}")
        require(type(evidence.effective_cap) is int and evidence.effective_cap == cap
                and type(evidence.engine_passes) is int and evidence.engine_passes == 1,
                f"effective cap changed or multiple engine passes: {evidence.role}")
        _pre_send_attempt(evidence, attempts)
        finish, prompt, count, api_reused = _usage(evidence.response)
        raw = _slice(logs.tokens, evidence.tokens, token_offset, "token")
        server = _slice(logs.server, evidence.server, server_offset, "server log")
        engine = _slice(logs.engine, evidence.engine, engine_offset, "engine log")
        done = _line(server, server_offset, DONE_PREFIX, DONE, evidence.done, evidence, "server completion")
        require(done[3] == b"False" and done[2] != b"cancel", f"cancelled server completion: {evidence.role}")
        require(done[2].decode("ascii") == finish and int(done[1]) == count,
                f"server and HTTP finish or count disagree: {evidence.role}")
        summary = _line(engine, engine_offset, SUMMARY_PREFIX, SUMMARY, evidence.summary, evidence, "engine summary")
        require(evidence.summary.seen_at <= evidence.response_at + summary_wait_ticks,
                f"engine summary arrived after wait bound: {evidence.role}")
        engine_prompt, engine_reused, engine_read, engine_count = map(int, summary.groups())
        require((engine_prompt, engine_reused, engine_read) == (prompt, 0, prompt),
                f"engine summary does not show full-read/zero-reuse: {evidence.role}")
        require(engine_count == count, f"engine and HTTP completion count disagree: {evidence.role}")
        records.append(Capture(
            role=evidence.role, request=evidence.request, started=evidence.started, ended=evidence.closed_at,
            before=evidence.before, after=evidence.after, http_status=evidence.http_status,
            prompt_tokens=prompt, api_reused=api_reused, engine_reused=engine_reused, engine_read=engine_read,
            finish=finish, offset_before=token_offset, offset_after=evidence.tokens.end,
            completion_tokens=count, raw_sha256=sha256(raw).hexdigest(),
        ))
        token_offset, server_offset, engine_offset = evidence.tokens.end, evidence.server.end, evidence.engine.end
    require(server_offset == len(logs.server) and engine_offset == len(logs.engine), "unassigned server or engine log bytes")
    captures = tuple(records)
    compare_replay(expected_request, expected_prompt_tokens, captures, logs.tokens)
    return captures
