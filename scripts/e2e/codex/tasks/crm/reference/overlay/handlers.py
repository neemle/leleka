"""The http.server adapter: bytes in, bytes out."""

import json
import os
import sqlite3
import traceback
from http.server import BaseHTTPRequestHandler

from errors import PayloadTooLargeError, ValidationError
from responses import Response, error_response

MAX_BODY_BYTES = 1_000_000


class CRMRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "MiniCRM/1.0"

    @property
    def app(self):
        return self.server.app

    def log_message(self, fmt, *args):
        if os.environ.get("CRM_VERBOSE"):
            super().log_message(fmt, *args)

    def read_body(self):
        raw_length = self.headers.get("Content-Length")
        try:
            length = int(raw_length or 0)
        except ValueError:
            raise ValidationError("Content-Length must be a number")
        if length < 0:
            raise ValidationError("Content-Length must be a number")
        if length > MAX_BODY_BYTES:
            raise PayloadTooLargeError(
                "request body is larger than %d bytes" % MAX_BODY_BYTES
            )
        raw = self.rfile.read(length) if length > 0 else b""
        if not raw:
            return None
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise ValidationError("request body must be valid JSON")

    def process(self, method):
        body = self.read_body() if method in ("POST", "PUT", "PATCH") else None
        return self.app.handle(method, self.path, body)

    def send(self, response):
        self.send_response(response.status)
        if response.content_type:
            self.send_header("Content-Type", response.content_type)
        self.send_header("Content-Length", str(len(response.body)))
        for key, value in response.headers.items():
            self.send_header(key, value)
        self.end_headers()
        if response.body and self.command != "HEAD":
            self.wfile.write(response.body)

    def handle_one(self, method):
        try:
            response = self.process(method)
        except (BrokenPipeError, ConnectionResetError):
            return  # the client hung up; there is nobody left to answer
        except Exception as exc:
            response = error_response(exc)
            if response is None:
                response = self.unexpected_error(exc)
        try:
            self.send(response)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def unexpected_error(self, exc):
        """Log the failure server side, answer with a generic message."""
        traceback.print_exc()
        if isinstance(exc, sqlite3.IntegrityError):
            return Response(409, {"error": "the change conflicts with existing data"})
        return Response(500, {"error": "internal server error"})

    def do_GET(self):
        self.handle_one("GET")

    def do_HEAD(self):
        self.handle_one("HEAD")

    def do_POST(self):
        self.handle_one("POST")

    def do_PUT(self):
        self.handle_one("PUT")

    def do_DELETE(self):
        self.handle_one("DELETE")

    def do_PATCH(self):
        self.handle_one("PATCH")
