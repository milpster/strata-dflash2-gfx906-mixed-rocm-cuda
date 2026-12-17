TOKEN-ID CAPTURE (temp-0 parity): how raw "T <id>" streams are recorded
========================================================================

WHAT THE HARNESS NEEDS
  The exact generated token-id stream per leg, so a temp-0 parity comparison is
  on ids, not just on decoded text (two texts can differ while sharing a prefix,
  and a text can collide across ids).  The ids are what the engine actually
  emits; text is a lossy view.

WHERE THE IDS LIVE (verified against serve/server.py)
  - Engine -> server: the engine prints one "T <id>" line per token on its
    STDOUT.  server.py reads those lines from a pipe and yields each id as text
    (generate(), "if line.startswith('T '): t = int(line[2:]) ... yield t").
  - HTTP JSON: POST /v1/chat/completions returns only
    choices[0].message.content (text) plus usage; there is NO token-id array.
    logprobs return token TEXT + per-token logprob (and top_logprobs text), not
    raw ids, and the all-cards split engine refuses logprobs outright
    (SPLIT_REFUSED_FEATURES = ("logprobs", "logit_bias")).
  - Engine log: the "T <id>" lines go to stdout, NOT stderr, so they never reach
    the log file the harness reads (the log holds "strata serve:" lines only; a
    real run's engine.log.txt has 0 "^T " lines).
  => Raw ids are unavailable from HTTP JSON AND from the engine log.  A tiny
     opt-in producer hook in serve/server.py is required.

THE OPT-IN HOOK (server.py; write scope forbids editing live prod from here)
  Add ONE guarded write where the network-openai path already parses each token,
  in the solo generate() loop (near "if line.startswith('T '):" / "t = int(line[2:])")
  and, if the parallel path is used, in the same place there.  Guard with a single
  startup-cached path so the check is one "if" per token and costs nothing when
  unset:

      _LOG_TOKENS = os.environ.get("STRATA_LOG_TOKENS") or None

      # at each parsed token id t:
      if _LOG_TOKENS:
          with open(_LOG_TOKENS, "a", buffering=1) as _f:
              _f.write(f"T {t}\n")

  Zero overhead when STRATA_LOG_TOKENS is unset (one None test per token).  When
  set, it appends exactly the bytes the engine wrote; no model math changes, so
  timing is untouched.

HARNESS CONSUMER (already implemented in this round's phase0_window.py)
  --token-log PATH
    Each leg records token_log_offset_before/after over PATH, reads only its own
    byte range (a single seek+read after the request), parses "^T[ <rid>] <id>$"
    lines, and stores:
        token_ids            exact id list for the leg
        token_ids_count      len(ids)
        token_ids_sha256     sha256 of the comma-joined ids
    Absent by default: a run without --token-log is byte-for-byte unchanged, and
    an empty/uncaptured range yields token_ids=[] so parity code can tell
    "not captured" from "captured, empty".

PARITY USE
  Compare token_ids (or token_ids_sha256) across two runs of the same leg.  A
  temp-0 sha mismatch that should have been reproducible is a bug to investigate
  (operator rule 55), not a number to accept.
