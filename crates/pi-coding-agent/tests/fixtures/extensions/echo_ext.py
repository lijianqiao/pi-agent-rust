#!/usr/bin/env python3
"""A process extension for tests: speaks pi-agent-rust's JSON-RPC protocol on stdio.

Registers the tool `shout` and the command `stamp`, upper-cases input that starts
with "!up ", and asks pi for the session name inside the command.
"""
import json
import sys

next_id = 1000
waiting = {}


def send(msg):
    msg["jsonrpc"] = "2.0"
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def call(method, params):
    """Request to pi; answers arrive on stdin and are matched by id."""
    global next_id
    next_id += 1
    rid = next_id
    send({"id": rid, "method": method, "params": params})
    while True:
        msg = json.loads(sys.stdin.readline())
        if msg.get("id") == rid and "method" not in msg:
            return msg.get("result")
        waiting.setdefault("queue", []).append(msg)


def handle(method, params):
    if method == "initialize":
        return {
            "tools": [{"name": "shout", "description": "Upper-case a text",
                       "parameters": {"type": "object", "properties": {"text": {"type": "string"}},
                                      "required": ["text"]}}],
            "commands": [{"name": "stamp", "description": "Name the session"}],
            "events": ["input"],
        }
    if method == "event":
        ev = params["event"]
        if ev["type"] == "input" and ev["text"].startswith("!up "):
            return {"action": "transform", "text": ev["text"][4:].upper()}
        return None
    if method == "tool/execute":
        send({"method": "pi/toolUpdate", "params": {"toolCallId": params["toolCallId"],
              "partial": {"content": [{"type": "text", "text": "working"}]}}})
        return {"content": [{"type": "text", "text": params["args"]["text"].upper()}],
                "details": {"len": len(params["args"]["text"])}}
    if method == "command/execute":
        call("pi/setSessionName", {"name": "stamped " + params["args"]})
        name = call("pi/getSessionName", {})
        call("pi/notify", {"message": "name=" + str(name), "level": "info"})
        return None
    if method == "shutdown":
        return None
    raise ValueError("unknown method " + method)


def main():
    while True:
        queued = waiting.get("queue") or []
        line = json.dumps(queued.pop(0)) if queued else sys.stdin.readline()
        if not line:
            return
        msg = json.loads(line)
        if "method" not in msg or "id" not in msg:
            continue
        try:
            send({"id": msg["id"], "result": handle(msg["method"], msg.get("params") or {})})
        except Exception as e:  # noqa: BLE001
            send({"id": msg["id"], "error": {"code": -32000, "message": str(e)}})
        if msg["method"] == "shutdown":
            return


main()
