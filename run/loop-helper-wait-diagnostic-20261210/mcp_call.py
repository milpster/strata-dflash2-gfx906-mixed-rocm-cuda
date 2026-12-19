#!/usr/bin/env python3
"""Minimal stdio MCP client for the configured Serena server.

The opencode MCP pool leaves serena "idle" and tool calls hang, while the same
command line works directly.  Usage: mcp_call.py <cwd> <tool> [json-args]
Prints the first text content block of the tool result and exits 0, or exits 1
with a diagnostic.  No third-party dependencies.
"""
import json, subprocess, sys, select, time

def main():
    if len(sys.argv) < 3:
        print("usage: mcp_call.py <cwd> <tool> [json-args]", file=sys.stderr)
        return 2
    cwd, tool = sys.argv[1], sys.argv[2]
    args = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    cmd = ["uvx", "--from", "serena-agent", "serena", "start-mcp-server", "--project-from-cwd"]
    p = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, bufsize=1)
    def send(obj):
        p.stdin.write(json.dumps(obj) + "\n")
        p.stdin.flush()
    send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
          "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                     "clientInfo": {"name": "fixer", "version": "0"}}})
    deadline = time.time() + 300
    initialized = False
    try:
        while time.time() < deadline:
            if not select.select([p.stdout], [], [], max(0.1, min(5, deadline - time.time())))[0]:
                continue
            line = p.stdout.readline()
            if not line:
                print("mcp_call: server closed stdout", file=sys.stderr)
                return 1
            try:
                o = json.loads(line)
            except Exception:
                continue
            if o.get("id") == 1 and not initialized:
                send({"jsonrpc": "2.0", "method": "notifications/initialized"})
                send({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                      "params": {"name": tool, "arguments": args}})
                initialized = True
            elif o.get("id") == 3:
                if "error" in o:
                    print(json.dumps(o["error"])[:4000])
                    return 1
                for block in o.get("result", {}).get("content", []):
                    if block.get("type") == "text":
                        print(block["text"])
                        return 0
                print(json.dumps(o.get("result"))[:4000])
                return 1
        print("mcp_call: timed out waiting for tool result", file=sys.stderr)
        return 1
    finally:
        p.kill()

if __name__ == "__main__":
    sys.exit(main())
