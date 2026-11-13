#!/usr/bin/env python3
"""Tiny HTTP → HTTPS redirect so mistyped http:// URLs still open the UI."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--https-port", type=int, default=8444)
    args = parser.parse_args()

    https_port = args.https_port

    class Handler(BaseHTTPRequestHandler):
        def _redirect(self) -> None:
            host = self.headers.get("Host", "127.0.0.1").split(":")[0]
            loc = f"https://{host}:{https_port}{self.path}"
            body = (
                "<!doctype html><meta charset=utf-8>"
                f"<meta http-equiv=refresh content='0;url={loc}'>"
                f"<p>Fitting Room moved to HTTPS. "
                f"<a href='{loc}'>Continue to {loc}</a></p>"
            ).encode()
            self.send_response(302)
            self.send_header("Location", loc)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            self._redirect()

        def do_HEAD(self) -> None:  # noqa: N802
            self._redirect()

        def log_message(self, fmt: str, *a) -> None:
            return

    server = ThreadingHTTPServer((args.bind, args.port), Handler)
    print(f"http://{args.bind}:{args.port} → https://<host>:{https_port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
