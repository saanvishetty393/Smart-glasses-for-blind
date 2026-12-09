#!/usr/bin/env python3
"""Serve the Smart Glasses PWA companion app over HTTP on your local hotspot."""

from __future__ import annotations

import argparse
import functools
import http.server
import socket
import socketserver
from pathlib import Path

WEBAPP_DIR = Path(__file__).resolve().parent / "webapp"


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    """Static handler with clean MIME types and zero-cache for sw.js."""

    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".webmanifest": "application/manifest+json",
        ".mp3": "audio/mpeg",
        ".json": "application/json",
        ".js": "application/javascript",
    }

    def end_headers(self) -> None:
        if self.path.endswith("sw.js"):
            self.send_header("Cache-Control", "no-store")
        super().end_headers()


def detect_lan_ip() -> str:
    """Return the active LAN/hotspot IP address if available."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Smart Glasses Companion PWA")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    args = parser.parse_args()

    handler = functools.partial(QuietHandler, directory=str(WEBAPP_DIR))
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer((args.host, args.port), handler) as httpd:
        lan_ip = detect_lan_ip()
        print("Smart Glasses Companion App running:")
        print(f"  Local:   http://localhost:{args.port}/")
        print(f"  Phone:   http://{lan_ip}:{args.port}/  (open this in mobile Chrome over HTTP)")
        print("Press Ctrl-C to stop.")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")


if __name__ == "__main__":
    main()
