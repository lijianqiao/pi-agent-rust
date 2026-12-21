#!/usr/bin/env python3
"""A small MCP server for tests: stdio by default, Streamable HTTP with `--http`.

Tools: echo(text), add(a, b), fail(), progress(steps) (sends notifications/progress),
roots() (asks the client for roots/list). Resources: mem://hello, paginated tools/list.
Written for pi-agent-rust's tests; not part of the original pi.
"""
import json
import sys
import threading

TOOLS = [
    {"name": "echo", "description": "Echo text back", "inputSchema": {
        "type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "add", "description": "Add two numbers", "inputSchema": {
        "type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}}},
    {"name": "fail", "description": "Always fails", "inputSchema": {"type": "object"}},
    {"name": "progress", "description": "Reports progress", "inputSchema": {"type": "object"}},
    {"name": "roots", "description": "Asks the client for its roots", "inputSchema": {"type": "object"}},
]


class Server:
    def __init__(self, send):
        self.send = send
        self.next_id = 1000
        self.waiting = {}

    def ask(self, method, params=None):
        """Send a request to the client and wait for its answer (stdio mode only)."""
        self.next_id += 1
        rid = self.next_id
        ev = threading.Event()
        self.waiting[rid] = [ev, None]
        msg = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg)
        ev.wait(5)
        return self.waiting.pop(rid)[1]

    def handle(self, msg):
        """Returns the response for a request, or None."""
        if "method" not in msg:
            entry = self.waiting.get(msg.get("id"))
            if entry:
                entry[1] = msg
                entry[0].set()
            return None
        method = msg["method"]
        params = msg.get("params") or {}
        if "id" not in msg:
            return None
        rid = msg["id"]

        def ok(result):
            return {"jsonrpc": "2.0", "id": rid, "result": result}

        if method == "initialize":
            return ok({"protocolVersion": params.get("protocolVersion", "2025-06-18"),
                       "capabilities": {"tools": {"listChanged": True}, "resources": {}},
                       "serverInfo": {"name": "mock", "version": "1.0"},
                       "instructions": "Mock server for tests."})
        if method == "ping":
            return ok({})
        if method == "tools/list":
            # two pages
            if params.get("cursor") == "p2":
                return ok({"tools": TOOLS[2:]})
            return ok({"tools": TOOLS[:2], "nextCursor": "p2"})
        if method == "tools/call":
            name = params.get("name")
            args = params.get("arguments") or {}
            if name == "echo":
                return ok({"content": [{"type": "text", "text": args.get("text", "")}]})
            if name == "add":
                s = args.get("a", 0) + args.get("b", 0)
                return ok({"content": [{"type": "text", "text": str(s)}], "structuredContent": {"sum": s}})
            if name == "fail":
                return ok({"content": [{"type": "text", "text": "it failed"}], "isError": True})
            if name == "progress":
                token = (params.get("_meta") or {}).get("progressToken")
                if token is not None:
                    for i in range(1, 3):
                        self.send({"jsonrpc": "2.0", "method": "notifications/progress",
                                   "params": {"progressToken": token, "progress": i, "total": 2}})
                return ok({"content": [{"type": "text", "text": "done"}]})
            if name == "roots":
                answer = self.ask("roots/list")
                roots = ((answer or {}).get("result") or {}).get("roots", [])
                return ok({"content": [{"type": "text", "text": ",".join(r["uri"] for r in roots)}]})
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": "Unknown tool " + str(name)}}
        if method == "resources/list":
            return ok({"resources": [{"uri": "mem://hello", "name": "hello", "mimeType": "text/plain"}]})
        if method == "resources/read":
            return ok({"contents": [{"uri": params.get("uri"), "mimeType": "text/plain", "text": "hello resource"}]})
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "Method not found: " + method}}


def run_stdio():
    lock = threading.Lock()

    def send(msg):
        with lock:
            sys.stdout.write(json.dumps(msg) + "\n")
            sys.stdout.flush()

    server = Server(send)
    print("mock server ready", file=sys.stderr, flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)

        def work(m=msg):
            resp = server.handle(m)
            if resp is not None:
                send(resp)
        # Requests run on threads so a tool can wait for the client's answer.
        threading.Thread(target=work, daemon=True).start()


def run_http(port_file):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    sessions = set()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            msg = json.loads(body)
            if msg.get("method") != "initialize":
                if self.headers.get("Mcp-Session-Id") not in sessions:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
            if self.headers.get("Authorization") != "Bearer secret":
                self.send_response(401)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            events = []
            server = Server(events.append)
            resp = server.handle(msg)
            if resp is None:
                self.send_response(202)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            headers = {}
            if msg.get("method") == "initialize":
                sid = "session-%d" % (len(sessions) + 1)
                sessions.add(sid)
                headers["Mcp-Session-Id"] = sid
            if events:
                # Progress notifications and the response on one SSE stream.
                data = "".join("id: %d\ndata: %s\n\n" % (i, json.dumps(e)) for i, e in enumerate(events + [resp]))
                ctype = "text/event-stream"
            else:
                data = json.dumps(resp)
                ctype = "application/json"
            raw = data.encode()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self.send_response(405)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_DELETE(self):
            sessions.discard(self.headers.get("Mcp-Session-Id"))
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    with open(port_file, "w") as f:
        f.write(str(httpd.server_address[1]))
    httpd.serve_forever()


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--http":
        run_http(sys.argv[2])
    else:
        run_stdio()
