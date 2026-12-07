#!/usr/bin/env python3
# w2_leg2_body_20261207.py - build the W2/M3 restart LEG-2 request body: the FAITHFUL
# multi-turn messages array [user, assistant, user].
#
# WHY THIS EXISTS: the engine's disk-cache lookup mounts the deepest strictly eligible
# TOKEN PREFIX of the rendered prompt (conversation_disk_cache.hpp best()); the conv-copy
# guards PROVED the faithful multi-turn re-render mounts the deepest anchor while a
# content-only rewrite mounts a lower rung. ab9_driver CANNOT send this shape: its
# --request-template guard refuses any template carrying "messages" (ab9_driver.py:472-476)
# and --prompt-file sends a single user message - so leg 2 rides this body via curl.
#
# usage: w2_leg2_body_20261207.py <leg1-prompt-file> <leg1-reply-file> [question] [max_tokens]
#   leg1-prompt-file: leg 1's prompt file, byte-identical to what the driver sent
#   leg1-reply-file:  leg 1's generated text (ab9_driver --text-out) - the assistant turn
#   question:         the new user turn (default: a fixed short continuation)
#   max_tokens:       leg 2's generation budget (default 256)
import json, sys, pathlib

if len(sys.argv) < 3:
    raise SystemExit(__doc__)
prompt = pathlib.Path(sys.argv[1]).read_text()
reply = pathlib.Path(sys.argv[2]).read_text()
question = sys.argv[3] if len(sys.argv) > 3 else "Continue the same task."
max_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 256
body = {
    "messages": [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": reply},
        {"role": "user", "content": question},
    ],
    "max_tokens": max_tokens,
}
print(json.dumps(body))
