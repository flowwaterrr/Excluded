"""Serve web/index.html and one JSON endpoint. No dependencies, no network."""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import run

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "web" / "index.html"
STORE = ROOT / "store" / "memory.rl"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/ask":
            question = parse_qs(parsed.query).get("q", [""])[0].strip()
            if not question:
                return self._send(400, {"error": "q is required"}, "application/json")
            result = run.recall(STORE, question, write=False)
            payload = run.ask_payload(STORE, result)
            return self._send(200, payload, "application/json")
        if parsed.path in ("/", "/index.html"):
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        return self._send(404, {"error": "not found"}, "application/json")

    def _send(self, status, body, content_type):
        data = body if isinstance(body, bytes) else json.dumps(
            body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    if not (STORE.is_file() and STORE.stat().st_size > 0):
        raise SystemExit(f"no store at {STORE}")
    print(f"http://127.0.0.1:{port}/  (store: {STORE.relative_to(ROOT)})")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
