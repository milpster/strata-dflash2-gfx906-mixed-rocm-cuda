"""The 3-row A/B for strata_rejected_tool_calls on a failed retry: deployed wrapper vs the ported union.

Run from a scratch root (a copy of run/port0218-server with serve/server.py swapped for the arm under test):
    PYTHONPATH=$PWD python3 ab_old_field_3row.py
Scripted engine, port 0, no GPU.  Prints one JSON line per row.

Rows (the oracle's shape):
  1 bare     trailing <function=tools.write>            (the incident form)
  2 wrapped  trailing <function=tools.write>
  3 compound wrapped MID tools.write + trailing tools.edit

What each arm should answer (the oracle's measured A/B):
  deployed cbc17be7 : 1 -> null                2 -> [tools.write]             3 -> [tools.write, tools.edit]
  ported round-2    : 1 -> [tools.write]       2 -> [tools.write]             3 -> [tools.edit]  (the loss)
  ported round-3    : 1 -> [tools.write]       2 -> [tools.write]             3 -> [tools.write, tools.edit]
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

# The root is the directory that holds serve/server.py: the file runs either from the scratch root
# (parents[0]) or from the deliverable dir one level down in the worktree (parents[1]).
_HERE = Path(__file__).resolve()
ROOT = next(d for d in (_HERE.parent, *_HERE.parents) if (d / "serve" / "server.py").is_file())
sys.path.insert(0, str(ROOT))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402
P = {"type": "object", "properties": {"command": {"type": "string"}, "description": {"type": "string"},
                                      "file_path": {"type": "string"}, "content": {"type": "string"},
                                      "code": {"type": "string"}, "old": {"type": "string"}}}
# "write" is deliberately NOT declared: declaring it makes tools.write an unambiguous alias (frontend #4751).
EXEC_TOOLS = [{"name": "execute", "parameters": P}, {"name": "read", "parameters": P}]
OPENAI_EXEC = [{"type": "function", "function": t} for t in EXEC_TOOLS]
THINK = "</think>\n\n"
TOOLS_WRITE = "tools.write"


def call(name, **params):
    body = "".join("<parameter=%s>\n%s\n</parameter>\n" % (k, v) for k, v in params.items())
    return "<tool_call>\n<function=%s>\n%s</function>\n</tool_call>" % (name, body)


def bare(name, **params):
    body = "".join("<parameter=%s>\n%s\n</parameter>\n" % (k, v) for k, v in params.items())
    return "<function=%s>\n%s</function>" % (name, body)


class Scripted(MockEngine):
    """Each generate() call gets the next text; the last one repeats."""

    def __init__(self, tok, texts):
        super().__init__(tok, "x", max_context=32768)
        self.texts, self.prompts = list(texts), []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        text = self.texts[min(len(self.prompts) - 1, len(self.texts) - 1)]
        yield from (self.tok.encode(text) + self.tok.encode("<|im_end|>", parse_special=True))[:max_new]


ROWS = {
    "1_bare_trailing": THINK + "Let me save that.\n" + bare(TOOLS_WRITE, path="a.md", content="x"),
    "2_wrapped_trailing": THINK + "Let me save that.\n" + call(TOOLS_WRITE, path="a.md", content="x"),
    "3_wrapped_mid_and_trailing": (THINK + "Let me save that.\n" + call(TOOLS_WRITE, path="a.md", content="x")
                                   + "\nAnd the other file.\n" + call("tools.edit", path="a.md", old="x")),
}


def run(tok, first):
    engine = Scripted(tok, [first, "I cannot write files here."])
    svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
    httpd = serve(svc, port=0)
    base = "http://127.0.0.1:%d" % httpd.server_address[1]
    try:
        body = {"model": "m", "max_tokens": 4000, "tools": OPENAI_EXEC,
                "messages": [{"role": "user", "content": "save the port"}]}
        req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            b = json.loads(r.read().decode())
        metric = None
        with urllib.request.urlopen(base + "/metrics/prometheus", timeout=30) as r:
            for line in r.read().decode().splitlines():
                if line.startswith("strata:tool_markup_retries_total "):
                    metric = float(line.split()[1])
        return {"old_field": b.get("strata_rejected_tool_calls"),
                "retry_marker": b.get("strata_tool_markup_retry"),
                "metric": metric,
                "prompts": len(engine.prompts),
                "tool_calls": [c["function"]["name"] for c in (b["choices"][0]["message"].get("tool_calls") or [])]}
    finally:
        httpd.server_close()
        httpd.shutdown()


def main():
    tok = ByteTokenizer()
    for name, first in ROWS.items():
        print(json.dumps({"row": name, **run(tok, first)}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
