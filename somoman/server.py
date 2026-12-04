"""HTTP server and scoped REST API for somoman."""

from __future__ import annotations

import json
import shlex
import sys
import time
import urllib.parse
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .auth import (
    ALL_SCOPES,
    ApiKeyStore,
    IpAccessControl,
    OAuthManager,
    Principal,
    SessionManager,
)
from .config import Config
from .discovery import discover_models
from .downloader import DownloadManager, InsufficientSpaceError, inspect_hf_repo
from .hardware import get_hardware_snapshot
from .profiles import ProfileStore
from .runners import InstanceManager

STATIC_DIR = Path(__file__).resolve().parent / "static"
SESSION_COOKIE = "somoman_session"


class SomomanApp:
    """Holds all application services and configuration."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.acl = IpAccessControl(
            cfg.network.allow_cidrs,
            cfg.network.deny_ips,
            cfg.network.trusted_proxies,
        )
        self.sessions = SessionManager(
            cfg.resolve_session_secret(),
            cfg.auth.session_ttl_hours * 3600,
        )
        self.keys = ApiKeyStore(cfg.server.data_dir / "api_keys.json")
        self.oauth = OAuthManager(cfg)
        self.profiles = ProfileStore(cfg.server.data_dir / "profiles.json")
        self.instances = InstanceManager(cfg, self.profiles)
        self.downloads = DownloadManager(cfg)

    def auto_start_default(self) -> None:
        """Auto-load the configured startup profile if no model is already running."""
        prof = self.profiles.get_startup_profile()
        if not prof:
            return
        if self.instances.list_instances():
            return
        try:
            inst = self.instances.start_instance(profile_id=prof["id"], exclusive=False)
            sys.stdout.write(f"[startup] auto-loaded default profile '{prof['id']}' ({inst['model_name']} on {inst['device']} port {inst['port']})\n")
            sys.stdout.flush()
        except Exception as exc:
            sys.stderr.write(f"[startup] failed to auto-load profile '{prof['id']}': {exc}\n")
            sys.stderr.flush()


def make_handler(app: SomomanApp) -> type[BaseHTTPRequestHandler]:
    class SomomanHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            ip = app.acl.effective_ip(self.client_address[0], self.headers)
            sys.stdout.write(f"[{time.strftime('%H:%M:%S')}] {ip} - {fmt % args}\n")
            sys.stdout.flush()

        def _base(self) -> str:
            return app.cfg.server.base_path

        def _check_ip(self) -> bool:
            ip = app.acl.effective_ip(self.client_address[0], self.headers)
            if not app.acl.is_allowed(ip):
                self._send_json({"error": "forbidden", "detail": f"IP {ip} is not allowed."}, HTTPStatus.FORBIDDEN)
                return False
            return True

        def _strip_base(self, path: str) -> str | None:
            bp = self._base()
            if not bp:
                return path
            if path == bp:
                return "__REDIRECT_SLASH__"
            prefix = bp + "/"
            if path.startswith(prefix):
                return "/" + path[len(prefix):]
            return None

        def _origin(self) -> str:
            if app.cfg.server.public_origin:
                return app.cfg.server.public_origin
            peer_ip = self.client_address[0]
            proto = "http"
            try:
                if app.acl._normalize_ip(peer_ip) in app.acl.trusted_proxies:
                    fp = self.headers.get("X-Forwarded-Proto")
                    if fp:
                        proto = fp.split(",")[0].strip()
            except ValueError:
                pass
            host = self.headers.get("Host") or f"{app.cfg.server.host}:{app.cfg.server.port}"
            return f"{proto}://{host}"

        def _cookie_session(self) -> dict[str, Any] | None:
            raw = self.headers.get("Cookie")
            if not raw:
                return None
            c = SimpleCookie()
            try:
                c.load(raw)
            except Exception:
                return None
            morsel = c.get(SESSION_COOKIE)
            if not morsel:
                return None
            return app.sessions.verify(morsel.value)

        def _authenticate(self, *, is_mutation: bool) -> tuple[Principal | None, int, str]:
            # 1) Check Bearer API key first (takes precedence for API clients)
            authz = (self.headers.get("Authorization") or "").strip()
            if authz.lower().startswith("bearer "):
                token = authz[7:].strip()
                principal = app.keys.verify_bearer(token)
                if principal is None:
                    return None, HTTPStatus.UNAUTHORIZED, "Invalid or revoked API key"
                return principal, HTTPStatus.OK, ""

            # 2) Check Google Web Session cookie
            sess = self._cookie_session()
            if sess is not None:
                if is_mutation:
                    csrf = (self.headers.get("X-Somoman-CSRF") or "").strip()
                    if not csrf or csrf != sess.get("csrf"):
                        return None, HTTPStatus.FORBIDDEN, "Missing or invalid CSRF token"
                return Principal(
                    kind="oauth_session",
                    subject=sess["email"],
                    provider=sess.get("provider", "google"),
                    scopes=frozenset({"*"}),
                    csrf_token=sess["csrf"],
                ), HTTPStatus.OK, ""

            # 3) If web_mode == "none" and API keys are not required, allow local single-user mode
            if app.cfg.auth.web_mode == "none" and not app.cfg.auth.require_api_key:
                return Principal(kind="local_open", subject="local", scopes=frozenset({"*"})), HTTPStatus.OK, ""

            return None, HTTPStatus.UNAUTHORIZED, "Authentication required (sign in with Google or provide a scoped Bearer API key)"

        def _require(self, scope: str, *, is_mutation: bool = False) -> Principal | None:
            principal, code, msg = self._authenticate(is_mutation=is_mutation)
            if principal is None:
                self._send_json({"ok": False, "error": msg}, code)
                return None
            if not principal.has_scope(scope):
                self._send_json(
                    {"ok": False, "error": f"API key lacks required scope '{scope}'"},
                    HTTPStatus.FORBIDDEN,
                )
                return None
            return principal

        def _send_json(self, data: Any, status: int = HTTPStatus.OK, extra_headers: list[tuple[str, str]] | None = None) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in extra_headers or []:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_redirect(self, location: str, status: int = HTTPStatus.FOUND, extra_headers: list[tuple[str, str]] | None = None) -> None:
            self.send_response(status)
            self.send_header("Location", location)
            self.send_header("Content-Length", "0")
            for k, v in extra_headers or []:
                self.send_header(k, v)
            self.end_headers()

        def _send_html(self, html: str, status: int = HTTPStatus.OK) -> None:
            body = html.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 2_000_000:
                raise ValueError("Request body too large")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def _cookie_header(self, value: str, max_age: int) -> str:
            path = (self._base() or "") + "/"
            parts = [
                f"{SESSION_COOKIE}={value}",
                f"Path={path}",
                f"Max-Age={max_age}",
                "HttpOnly",
                "SameSite=Lax",
            ]
            if app.cfg.auth.cookie_secure:
                parts.append("Secure")
            return "; ".join(parts)

        def do_GET(self) -> None:
            if not self._check_ip():
                return
            parsed = urllib.parse.urlparse(self.path)
            rel = self._strip_base(parsed.path)
            if rel == "__REDIRECT_SLASH__":
                self._send_redirect(self._base() + "/", HTTPStatus.MOVED_PERMANENTLY)
                return
            if rel is None:
                self._send_json({"error": "not found", "base_path": self._base() + "/"}, HTTPStatus.NOT_FOUND)
                return

            qs = urllib.parse.parse_qs(parsed.query)

            # UI entry page (serves SPA which handles Google sign-in screen when unauthenticated)
            if rel in ("/", "/index.html"):
                self._send_html((STATIC_DIR / "index.html").read_text(encoding="utf-8"))
                return

            # Auth endpoints (pluggable across Google, GitHub, Microsoft, Facebook, ...)
            if rel == "/auth/status":
                sess = self._cookie_session()
                authed = sess is not None or (app.cfg.auth.web_mode == "none")
                providers = app.oauth.describe_providers(self._origin(), self._base())
                self._send_json({
                    "authenticated": authed,
                    "web_mode": app.cfg.auth.web_mode,
                    "require_api_key": app.cfg.auth.require_api_key,
                    "providers": providers,
                    "user": {
                        "email": sess["email"],
                        "name": sess.get("name", ""),
                        "picture": sess.get("picture", ""),
                        "provider": sess.get("provider", "google"),
                    } if sess else None,
                    "csrf_token": sess["csrf"] if sess else "",
                    "all_scopes": list(ALL_SCOPES),
                })
                return

            if rel.startswith("/auth/") and rel.endswith("/login"):
                provider_id = rel[len("/auth/"):-len("/login")]
                if app.cfg.auth.web_mode == "none":
                    self._send_redirect(self._base() + "/")
                    return
                try:
                    redirect_uri = f"{self._origin()}{self._base()}/auth/{provider_id}/callback"
                    url = app.oauth.start_login(provider_id, redirect_uri)
                    self._send_redirect(url)
                except KeyError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
                except Exception as exc:
                    self._send_html(f"<h3>Sign-In Setup Required</h3><p>{exc}</p><p><a href='{self._base()}/'>Back</a></p>", HTTPStatus.BAD_REQUEST)
                return

            if rel.startswith("/auth/") and rel.endswith("/callback"):
                provider_id = rel[len("/auth/"):-len("/callback")]
                err = (qs.get("error") or [""])[0]
                if err:
                    self._send_html(f"<h3>Sign-In Cancelled</h3><p>{err}</p><p><a href='{self._base()}/'>Back</a></p>", HTTPStatus.FORBIDDEN)
                    return
                code = (qs.get("code") or [""])[0]
                state = (qs.get("state") or [""])[0]
                try:
                    ident = app.oauth.complete_callback(provider_id, code, state)
                    subject = ident.email or ident.username
                    token, _ = app.sessions.create(subject, ident.name, ident.picture, provider=ident.provider)
                    cookie = self._cookie_header(token, app.cfg.auth.session_ttl_hours * 3600)
                    self._send_redirect(self._base() + "/", HTTPStatus.FOUND, [("Set-Cookie", cookie)])
                except KeyError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
                except PermissionError as exc:
                    self._send_html(f"<h3>Access Denied</h3><p>{exc}</p><p><a href='{self._base()}/'>Back</a></p>", HTTPStatus.FORBIDDEN)
                except Exception as exc:
                    self._send_html(f"<h3>Sign-In Failed</h3><p>{exc}</p><p><a href='{self._base()}/'>Back</a></p>", HTTPStatus.BAD_REQUEST)
                return

            # API GET endpoints
            if rel == "/api/hardware":
                if not self._require("models:read"):
                    return
                self._send_json(get_hardware_snapshot(app.cfg.storage.models_dir, app.cfg.storage.min_free_gb))
                return

            if rel == "/api/models":
                if not self._require("models:read"):
                    return
                models = discover_models(app.cfg)
                profs = app.profiles.list_all()
                defaults = profs["defaults"]
                for m in models:
                    dpid = defaults.get(m["id"])
                    m["default_profile"] = dpid
                self._send_json({"models": models, "models_dir": str(app.cfg.storage.models_dir)})
                return

            if rel == "/api/instances":
                if not self._require("models:read"):
                    return
                self._send_json({
                    "instances": app.instances.list_instances(),
                    "hardware": get_hardware_snapshot(app.cfg.storage.models_dir, app.cfg.storage.min_free_gb),
                })
                return

            if rel.startswith("/api/instances/") and rel.endswith("/logs"):
                if not self._require("models:read"):
                    return
                iid = rel[len("/api/instances/"):-len("/logs")]
                iid = None if iid in ("", "active") else iid
                self._send_json({"logs": app.instances.read_logs(iid, 160)})
                return

            if rel == "/api/profiles":
                if not self._require("models:read"):
                    return
                self._send_json(app.profiles.list_all())
                return

            if rel == "/api/downloads":
                if not self._require("models:read"):
                    return
                self._send_json({"jobs": app.downloads.list_jobs(), "min_free_gb": app.cfg.storage.min_free_gb})
                return

            if rel == "/api/downloads/inspect":
                if not self._require("models:download"):
                    return
                repo = (qs.get("repo") or [""])[0]
                try:
                    self._send_json(inspect_hf_repo(repo, app.cfg))
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if rel == "/api/settings":
                if not self._require("models:read"):
                    return
                self._send_json({
                    "models_dir": str(app.cfg.storage.models_dir),
                    "min_free_gb": app.cfg.storage.min_free_gb,
                    "base_path": app.cfg.server.base_path,
                    "web_mode": app.cfg.auth.web_mode,
                    "require_api_key": app.cfg.auth.require_api_key,
                })
                return

            if rel == "/api/keys":
                if not self._require("keys:admin"):
                    return
                self._send_json({"keys": app.keys.list_keys(), "all_scopes": list(ALL_SCOPES)})
                return

            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if not self._check_ip():
                return
            parsed = urllib.parse.urlparse(self.path)
            rel = self._strip_base(parsed.path)
            if rel is None or rel == "__REDIRECT_SLASH__":
                self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                return

            if rel == "/auth/logout":
                cookie = self._cookie_header("", 0)
                self._send_json({"ok": True}, HTTPStatus.OK, [("Set-Cookie", cookie)])
                return

            try:
                if rel == "/api/instances/preview":
                    if not self._require("models:read", is_mutation=False):
                        return
                    body = self._read_json()
                    model, merged, used_prof = app.instances.resolve_launch(
                        model_id=body.get("model_id"),
                        profile_id=body.get("profile"),
                        params=body.get("params"),
                    )
                    argv, _, _ = app.instances.build_command(model, merged)
                    self._send_json({"ok": True, "cmd": shlex.join(argv), "profile": used_prof})
                    return

                if rel == "/api/instances/start":
                    if not self._require("models:run", is_mutation=True):
                        return
                    body = self._read_json()
                    inst = app.instances.start_instance(
                        model_id=body.get("model_id"),
                        profile_id=body.get("profile"),
                        params=body.get("params"),
                        exclusive=bool(body.get("exclusive", True)),
                    )
                    self._send_json({"ok": True, "instance": inst})
                    return

                if rel == "/api/instances/stop-all":
                    if not self._require("models:run", is_mutation=True):
                        return
                    res = app.instances.stop_all()
                    self._send_json({"ok": True, **res})
                    return

                if rel.startswith("/api/instances/") and rel.endswith("/stop"):
                    if not self._require("models:run", is_mutation=True):
                        return
                    iid = rel[len("/api/instances/"):-len("/stop")]
                    ok = app.instances.stop_instance(iid)
                    if not ok:
                        self._send_json({"ok": False, "error": f"Instance not found: {iid}"}, HTTPStatus.NOT_FOUND)
                        return
                    self._send_json({"ok": True, "stopped": iid})
                    return

                if rel.startswith("/api/instances/") and rel.endswith("/make-default"):
                    if not self._require("models:profiles", is_mutation=True):
                        return
                    iid = rel[len("/api/instances/"):-len("/make-default")]
                    body = self._read_json()
                    inst = next((i for i in app.instances.list_instances() if i["id"] == iid), None)
                    if not inst:
                        self._send_json({"ok": False, "error": f"Instance not found: {iid}"}, HTTPStatus.NOT_FOUND)
                        return
                    if not inst.get("model_id") or not inst.get("params"):
                        self._send_json({"ok": False, "error": "Can only snapshot somoman-managed instances as default"}, HTTPStatus.BAD_REQUEST)
                        return
                    prof_name = str(body.get("name") or inst["params"].get("alias") or inst["model_name"]).strip()
                    prof = app.profiles.upsert(
                        model_id=inst["model_id"],
                        params=inst["params"],
                        name=prof_name,
                        description=str(body.get("description") or "Saved from running instance"),
                        set_default=True,
                        set_startup=bool(body.get("set_startup", True)),
                    )
                    self._send_json({"ok": True, "profile": prof})
                    return

                if rel == "/api/profiles":
                    if not self._require("models:profiles", is_mutation=True):
                        return
                    body = self._read_json()
                    prof = app.profiles.upsert(
                        model_id=str(body.get("model_id") or ""),
                        params=body.get("params") or {},
                        name=body.get("name"),
                        description=str(body.get("description") or ""),
                        set_default=bool(body.get("set_default", False)),
                        set_startup=bool(body.get("set_startup", False)),
                    )
                    self._send_json({"ok": True, "profile": prof})
                    return

                if rel == "/api/profiles/default":
                    if not self._require("models:profiles", is_mutation=True):
                        return
                    body = self._read_json()
                    res = app.profiles.set_default(str(body.get("model_id") or ""), body.get("profile_id"))
                    self._send_json({"ok": True, **res})
                    return

                if rel == "/api/profiles/startup":
                    if not self._require("models:profiles", is_mutation=True):
                        return
                    body = self._read_json()
                    res = app.profiles.set_startup_profile(body.get("profile_id"))
                    self._send_json({"ok": True, **res})
                    return

                if rel == "/api/downloads":
                    if not self._require("models:download", is_mutation=True):
                        return
                    body = self._read_json()
                    job = app.downloads.start_download(
                        repo_id=str(body.get("repo_id") or ""),
                        files=body.get("files"),
                        target_subdir=body.get("target_subdir"),
                    )
                    self._send_json({"ok": True, "job": job}, HTTPStatus.ACCEPTED)
                    return

                if rel.startswith("/api/downloads/") and rel.endswith("/cancel"):
                    if not self._require("models:download", is_mutation=True):
                        return
                    jid = rel[len("/api/downloads/"):-len("/cancel")]
                    ok = app.downloads.cancel_job(jid)
                    if not ok:
                        self._send_json({"ok": False, "error": f"Download job not found: {jid}"}, HTTPStatus.NOT_FOUND)
                        return
                    self._send_json({"ok": True, "cancelled": jid})
                    return

                if rel == "/api/keys":
                    if not self._require("keys:admin", is_mutation=True):
                        return
                    body = self._read_json()
                    key = app.keys.create_key(str(body.get("name") or ""), list(body.get("scopes") or []))
                    self._send_json({"ok": True, "key": key}, HTTPStatus.CREATED)
                    return

                self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except InsufficientSpaceError as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.INSUFFICIENT_STORAGE)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)

        def do_PATCH(self) -> None:
            if not self._check_ip():
                return
            parsed = urllib.parse.urlparse(self.path)
            rel = self._strip_base(parsed.path)
            if rel == "/api/settings":
                if not self._require("keys:admin", is_mutation=True):
                    return
                try:
                    body = self._read_json()
                    updated = app.cfg.save_runtime_overrides(body)
                    self._send_json({"ok": True, **updated})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_DELETE(self) -> None:
            if not self._check_ip():
                return
            parsed = urllib.parse.urlparse(self.path)
            rel = self._strip_base(parsed.path)
            if rel is None:
                self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                return

            if rel.startswith("/api/profiles/"):
                if not self._require("models:profiles", is_mutation=True):
                    return
                pid = urllib.parse.unquote(rel[len("/api/profiles/"):])
                try:
                    ok = app.profiles.delete(pid)
                except ValueError as exc:
                    self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                if not ok:
                    self._send_json({"ok": False, "error": f"Profile not found: {pid}"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json({"ok": True, "deleted": pid})
                return

            if rel.startswith("/api/keys/"):
                if not self._require("keys:admin", is_mutation=True):
                    return
                kid = urllib.parse.unquote(rel[len("/api/keys/"):])
                ok = app.keys.revoke_key(kid)
                if not ok:
                    self._send_json({"ok": False, "error": f"Key not found: {kid}"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json({"ok": True, "revoked": kid})
                return

            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    return SomomanHandler


def create_server(cfg: Config) -> tuple[ThreadingHTTPServer, SomomanApp]:
    app = SomomanApp(cfg)
    httpd = ThreadingHTTPServer((cfg.server.host, cfg.server.port), make_handler(app))
    return httpd, app
