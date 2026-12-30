"""HTTP server for the dashboard: loopback only, and read only unless approvals are allowed.

`adsl ui --allow-approve` makes a key for the session. With it, the page can add one thing to the queue: the
answer to an investigation that waits. It cannot start one, change a limit or run anything by itself.
"""

from __future__ import annotations

import hmac
import json
import re
import socket
import sqlite3
import sys
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from socketserver import TCPServer
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import Field, ValidationError

from adsl.config import Lab
from adsl.contracts.base import Strict
from adsl.dashboard import data
from adsl.orchestration.approval import MAX_NOTE, answer_problem
from adsl.orchestration.lock import held
from adsl.orchestration.queue import ApproveItem, Queue
from adsl.orchestration.store import Store

HOST = "127.0.0.1"
STATIC = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/office.js": ("office.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
    "/mark.svg": ("mark.svg", "image/svg+xml"),
    "/favicon.ico": ("favicon.ico", "image/x-icon"),
}
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self';"
    " connect-src 'self'; img-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cache-Control": "no-store",
}
_ID = r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})"
_DETAIL = re.compile(f"/api/investigations/{_ID}")
_APPROVE = re.compile(f"/api/approve/{_ID}")
BODY_LIMIT_BYTES = 16_384
_REPORT = re.compile(f"/report/{_ID}")


class Answer(Strict):
    seen: str = Field(max_length=40)  # when the version on screen was saved
    note: str | None = Field(default=None, min_length=1, max_length=MAX_NOTE)
    papers: bool = True


class DashboardServer(ThreadingHTTPServer):
    # On Windows, SO_REUSEADDR (on by default in HTTPServer) lets two servers share a port.
    allow_reuse_address = sys.platform != "win32"
    daemon_threads = True

    def __init__(self, lab: Lab, port: int, key: str | None = None) -> None:
        self.lab = lab
        self.key = key  # None: nothing can be approved here
        super().__init__((HOST, port), Handler)

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        TCPServer.server_bind(self)  # HTTPServer's version also does a reverse DNS lookup
        self.server_name, self.server_port = self.server_address[:2]

    @property
    def url(self) -> str:
        return f"http://{HOST}:{self.server_port}/"


class Handler(BaseHTTPRequestHandler):
    server: DashboardServer
    server_version = "adsl"
    sys_version = ""
    timeout = 10

    def do_GET(self) -> None:
        if not self._allowed_host():
            return self._error(HTTPStatus.FORBIDDEN)
        try:
            self._route(urlsplit(self.path).path)
        except sqlite3.OperationalError:
            traceback.print_exc()
            self._error(HTTPStatus.SERVICE_UNAVAILABLE, "the database cannot be read right now")
        except ValidationError:
            traceback.print_exc()
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "saved by another version of ADSL; restart adsl ui")
        except ConnectionError:
            pass  # the browser went away
        except Exception:
            traceback.print_exc()  # to the console only; the reply stays generic
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self) -> None:
        match = _APPROVE.fullmatch(urlsplit(self.path).path)
        if self.server.key is None or not match:
            return self._refuse_method()
        length = self.headers.get("Content-Length", "")
        if not length.isdecimal() or int(length) > BODY_LIMIT_BYTES:
            self.close_connection = True
            return self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        body = self.rfile.read(int(length))
        if not self._allowed_host() or not self._own_page():
            return self._error(HTTPStatus.FORBIDDEN)
        if not hmac.compare_digest(self.headers.get("X-ADSL-Key", "").encode(), self.server.key.encode()):
            message = "this page cannot approve; open the address that adsl ui printed"
            return self._error(HTTPStatus.FORBIDDEN, message)
        try:
            self._approve(str(UUID(match[1])), Answer.model_validate_json(body))
        except ValidationError:
            self._error(HTTPStatus.BAD_REQUEST, "the answer is not valid")
        except ConnectionError:
            pass
        except Exception:
            traceback.print_exc()
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR)

    def _own_page(self) -> bool:
        """Other web pages can send requests here, but not under this origin nor as JSON."""
        origin = f"http://{self.headers['Host'].lower()}"
        kind = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
        return self.headers.get("Origin") == origin and kind == "application/json"

    def _approve(self, key: str, answer: Answer) -> None:
        store = Store(self.server.lab.db_path)
        try:
            state = store.load(key)
        except KeyError:
            return self._error(HTTPStatus.NOT_FOUND)
        problem = answer_problem(state, answer.note, answer.papers)
        if not problem and answer.seen != store.updated_at(key):
            problem = "it changed after you looked at it; review it again"
        if problem:
            return self._error(HTTPStatus.CONFLICT, problem)
        item = ApproveItem(
            investigation_id=key,
            title=state.request.title,
            profile=state.request.profile,
            offline=state.offline,
            **answer.model_dump(),
        )
        if Queue(self.server.lab.db_path).add_approval(item) is None:
            return self._error(HTTPStatus.CONFLICT, "an answer is already in the queue")
        self._json({"queued": True}, HTTPStatus.ACCEPTED)

    def __getattr__(self, name: str):
        if name.startswith("do_"):
            return self._refuse_method
        raise AttributeError(name)

    def _refuse_method(self) -> None:
        length = self.headers.get("Content-Length", "")
        if length.isdecimal():  # unread input would reset the connection on Windows
            self.rfile.read(min(int(length), 65536))
        if not self._allowed_host():
            return self._error(HTTPStatus.FORBIDDEN)
        self._error(HTTPStatus.METHOD_NOT_ALLOWED, extra={"Allow": "GET"})

    def _allowed_host(self) -> bool:
        """Refuses DNS rebinding: a foreign page reaches 127.0.0.1 under its own host name."""
        hosts = self.headers.get_all("Host", [])
        port = self.server.server_port
        return len(hosts) == 1 and hosts[0].lower() in (f"{HOST}:{port}", f"localhost:{port}")

    def _route(self, path: str) -> None:
        lab = self.server.lab
        if path in STATIC:
            name, kind = STATIC[path]
            return self._send(HTTPStatus.OK, kind, (files("adsl.dashboard") / "static" / name).read_bytes())
        if path == "/api/investigations":
            return self._json(data.investigations(lab))
        if path == "/api/compare":
            return self._json(data.compare(lab))
        if path == "/api/eda":
            return self._json(data.explorations(lab))
        if path.startswith("/api/eda/"):
            found = data.exploration(lab, path.removeprefix("/api/eda/"))
            return self._json(found) if found else self._error(HTTPStatus.NOT_FOUND)
        if path == "/api/live":
            return self._json(data.live(lab))
        if path == "/api/queue":
            able = {"approvals": self.server.key is not None, "worker": held(lab.runtime, "worker")}
            return self._json(data.queue(lab) | able)
        if path == "/api/tokens":
            return self._json(data.tokens(lab))
        if path == "/api/quota":
            return self._json(data.quota(lab))
        if match := _DETAIL.fullmatch(path):
            found = data.detail(lab, str(UUID(match[1])))
            return self._json(found) if found else self._error(HTTPStatus.NOT_FOUND)
        if match := _REPORT.fullmatch(path):
            report = data.report_path(lab, str(UUID(match[1])))
            if report.is_file():
                return self._send(HTTPStatus.OK, "text/plain", report.read_bytes())
        self._error(HTTPStatus.NOT_FOUND)

    def _json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK, extra=None) -> None:
        body = json.dumps(payload, allow_nan=False).encode()
        self._send(status, "application/json", body, extra)

    def _error(self, status: HTTPStatus, message: str | None = None, extra=None) -> None:
        self._json({"error": message or status.phrase.lower()}, status, extra)

    def _send(self, status, content_type: str, body: bytes, extra=None) -> None:
        self.send_response(status)
        headers = {"Content-Type": f"{content_type}; charset=utf-8", "Content-Length": str(len(body))}
        for name, value in {**headers, **SECURITY_HEADERS, **(extra or {})}.items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_error(self, code, message=None, explain=None) -> None:
        """The base class calls this for malformed requests; keep those replies generic too."""
        self._error(HTTPStatus(code))

    def log_message(self, format, *args) -> None:
        pass  # polling would flood the console
