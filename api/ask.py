"""Vercel Python serverless function for live circular Q&A (POST /api/ask)."""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from inforce.live_ask import ask_live  # noqa: E402

MAX_BODY_BYTES = 4096
GENERIC_ERROR = "Something went wrong. Please try again."


def handle_ask_payload(raw_body: bytes) -> tuple[int, dict[str, Any]]:
    """Validate a raw POST body and return (http_status, json_dict)."""
    if not raw_body:
        return 400, {"error": "Request body is required."}
    if len(raw_body) > MAX_BODY_BYTES:
        return 400, {"error": "Request body is too large (limit 4 KB)."}

    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return 400, {"error": "Request body must be valid JSON."}

    if not isinstance(payload, dict):
        return 400, {"error": "Request body must be a JSON object."}

    question = payload.get("question")
    as_of = payload.get("as_of")
    if not isinstance(question, str):
        return 400, {"error": "Field 'question' must be a string."}
    if as_of is not None and not isinstance(as_of, str):
        return 400, {"error": "Field 'as_of' must be a string or null."}

    try:
        result = ask_live(question, as_of=as_of)
    except ValueError as exc:
        return 400, {"error": str(exc)}
    except Exception:
        return 500, {"error": GENERIC_ERROR}

    return 200, result


class handler(BaseHTTPRequestHandler):
    """Vercel-compatible HTTP request handler for POST /api/ask."""

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def do_POST(self) -> None:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self._send_json(400, {"error": "Content-Length header is required."})
            return
        try:
            content_length = int(raw_len)
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header."})
            return

        if content_length <= 0:
            self._send_json(400, {"error": "Request body is required."})
            return
        if content_length > MAX_BODY_BYTES:
            self._send_json(400, {"error": "Request body is too large (limit 4 KB)."})
            return

        raw_body = self.rfile.read(content_length)
        status, payload = handle_ask_payload(raw_body)
        self._send_json(status, payload)

    def do_GET(self) -> None:
        self._send_json(405, {"error": "Method not allowed. Use POST."})
