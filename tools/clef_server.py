"""Keep Clef loaded and answer requests over HTTP on 127.0.0.1 (started by `./clef.sh serve`).

POST /v1/systemone   body = a decide request ({"state": ..., "questions": ...}); returns the answers
GET  /health         200 once the model is loaded
Every request needs `Authorization: Bearer <key>` (the key in run/api_key). One request at a time.
"""
import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from clef_decide import check_online, load_clef  # same folder


def make_handler(answer, key):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self):
            if self.headers.get("Authorization") == f"Bearer {key}":
                return True
            self._send(401, {"error": "missing or wrong API key"})
            return False

        def do_GET(self):
            if not self._authorized():
                return
            if self.path == "/health":
                self._send(200, {"status": "ok"})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._authorized():
                return
            if self.path != "/v1/systemone":
                return self._send(404, {"error": "not found"})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if not isinstance(req, dict) or "state" not in req or "questions" not in req:
                    raise ValueError("a request needs 'state' and 'questions'")
                req.setdefault("model", "clef")
                with lock:
                    out = answer(req)
            except Exception as e:  # report bad requests instead of crashing the server
                return self._send(400, {"error": f"{type(e).__name__}: {e}"})
            self._send(200, out)

        def log_message(self, fmt, *args):
            sys.stderr.write("[clef-server] " + fmt % args + "\n")

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--api-key-file", required=True)  # a file, so the key never shows in `ps`
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    check_online("tools/clef_server.py")
    key = Path(a.api_key_file).read_text().strip()
    server = HTTPServer(("127.0.0.1", a.port), None)  # bind first: fail fast if the port is taken
    print(f"[clef-server] loading {a.model_dir} ...", file=sys.stderr, flush=True)
    model, processor, systemone = load_clef(a.model_dir, a.device)
    server.RequestHandlerClass = make_handler(lambda req: systemone(model, processor, req), key)
    print(f"[clef-server] ready on 127.0.0.1:{a.port}", file=sys.stderr, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
