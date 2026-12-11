"""Serve web/index.html and two JSON endpoints. No dependencies, no network.

    python serve.py                 # demo copy at store/demo.rl
    python serve.py 8000 --store /tmp/try.rl

`GET /api/ask` reads. `POST /api/remember` writes one turn — the same
`run.remember` the CLI calls. The committed store is never the write target:
the default is `store/demo.rl`, copied from `store/memory.rl` on first start
and ignored by git, so a restart proves the write survived without dirtying
the file a judge is reading.
"""
import json
import shutil
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import run

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "web" / "index.html"
COMMITTED = ROOT / "store" / "memory.rl"
STORE = ROOT / "store" / "demo.rl"
WRITE_LOCK = threading.Lock()


def ensure_store() -> None:
    if not STORE.exists():
        if not COMMITTED.is_file():
            raise SystemExit(f"no store at {COMMITTED}")
        shutil.copyfile(COMMITTED, STORE)


def check_store(store: Path) -> None:
    """The committed store is evidence, not a scratch file."""
    if store.resolve() == COMMITTED.resolve():
        raise SystemExit(
            "serve: --store points at the committed store.\n"
            "  its sha256 is quoted in the docs, and one ask would change it.\n"
            "  use the default (store/demo.rl, a git-ignored copy) or another copy.")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/ask":
            question = parse_qs(parsed.query).get("q", [""])[0].strip()
            if not question:
                return self._send(400, {"error": "q is required"}, "application/json")
            # write=True on purpose: a question typed into the page is a
            # question, and the ledger is the point. Ask it here and the
            # `EXCLUDED` edges land in the store you are looking at, so the
            # money query counts this click too. `demo.rl` is a git-ignored
            # copy, so the committed store stays clean.
            with WRITE_LOCK:
                result = run.recall(STORE, question, write=True, hide_recent=False)
            payload = run.ask_payload(STORE, result, recorded=True)
            return self._send(200, payload, "application/json")
        if parsed.path in ("/", "/index.html"):
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        return self._send(404, {"error": "not found"}, "application/json")

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/remember":
            return self._send(404, {"error": "not found"}, "application/json")
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return self._send(400, {"error": "body must be JSON"}, "application/json")
        text = (body.get("text") or "").strip()
        if not text:
            return self._send(400, {"error": "text is required"}, "application/json")
        try:
            with WRITE_LOCK:
                out = run.remember(text, STORE, ts=body.get("ts"),
                                   aspect=body.get("aspect"),
                                   entity=body.get("entity"))
        except SystemExit as exc:
            return self._send(400, {"error": str(exc)}, "application/json")
        return self._send(200, {"ok": True, **out})

    def _send(self, status, body, content_type="application/json"):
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
    global STORE
    args = list(sys.argv[1:])
    port = 8000
    if args and args[0].isdigit():
        port = int(args.pop(0))
    if "--store" in args:
        STORE = Path(args[args.index("--store") + 1])
    ensure_store()
    check_store(STORE)
    print(f"http://127.0.0.1:{port}/  (store: {STORE})")
    print("  writes go to that store; store/memory.rl is never modified")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
