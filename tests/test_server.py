"""End-to-end HTTP tests for somoman auth, scopes, profiles, settings, and IP ACL."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from somoman.config import Config
from somoman.server import create_server


@pytest.fixture()
def live_server(tmp_path: Path):
    cfg = Config()
    cfg.server.host = "127.0.0.1"
    cfg.server.port = 0  # OS-assigned ephemeral port
    cfg.server.base_path = "/internal/models"
    cfg.server.data_dir = tmp_path / "data"
    cfg.storage.models_dir = tmp_path / "models"
    cfg.storage.models_dir.mkdir(parents=True)
    cfg.storage.min_free_gb = 1.0
    cfg.auth.web_mode = "google"
    cfg.auth.require_api_key = True
    cfg.ensure_dirs()

    # Create a dummy GGUF file so discovery finds 1 model
    m_dir = cfg.storage.models_dir / "tiny-demo"
    m_dir.mkdir()
    (m_dir / "tiny-demo.gguf").write_bytes(b"NOTGGUF" + b"\x00" * 128)

    httpd, app = create_server(cfg)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base_url = f"http://127.0.0.1:{port}/internal/models"
    try:
        yield base_url, app
    finally:
        httpd.shutdown()
        httpd.server_close()


def _req(url: str, *, method: str = "GET", headers: dict[str, str] | None = None, body: dict | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            payload = json.loads(raw)
        except Exception:
            payload = {"raw": raw}
        return exc.code, payload


def test_scoped_api_keys_and_google_session_and_ip_acl(live_server) -> None:
    base, app = live_server

    # 1. Unauthenticated API request is blocked (401)
    code, _ = _req(f"{base}/api/models")
    assert code == 401

    # 1b. Auth status advertises enabled providers and unknown provider returns 404
    code, status_data = _req(f"{base}/auth/status")
    assert code == 200
    assert status_data["authenticated"] is False
    assert [p["id"] for p in status_data["providers"]] == ["google"]
    code, _ = _req(f"{base}/auth/nonexistent/login")
    assert code == 404

    # 2. Router IP 192.168.1.1 forwarded by trusted local proxy is blocked (403)
    code, _ = _req(f"{base}/auth/status", headers={"X-Real-IP": "192.168.1.1"})
    assert code == 403

    # 3. Read-only API key can list models but cannot create profiles or keys
    ro_key = app.keys.create_key("ro", ["models:read"])["token"]
    code, data = _req(f"{base}/api/models", headers={"Authorization": f"Bearer {ro_key}"})
    assert code == 200
    assert len(data["models"]) == 1
    model_id = data["models"][0]["id"]

    code, _ = _req(
        f"{base}/api/profiles",
        method="POST",
        headers={"Authorization": f"Bearer {ro_key}"},
        body={"model_id": model_id, "name": "blocked", "params": {"parallel": 4}},
    )
    assert code == 403

    # 4. Profiles-scoped API key can create and set default profile
    prof_key = app.keys.create_key("prof", ["models:read", "models:profiles"])["token"]
    code, res = _req(
        f"{base}/api/profiles",
        method="POST",
        headers={"Authorization": f"Bearer {prof_key}"},
        body={"model_id": model_id, "name": "Fast Preset", "params": {"parallel": 8}, "set_default": True},
    )
    assert code == 200
    assert res["profile"]["id"] == "fast-preset"
    assert res["profile"]["is_default"] is True

    # 4b. Set startup auto-load profile
    code, sres = _req(
        f"{base}/api/profiles/startup",
        method="POST",
        headers={"Authorization": f"Bearer {prof_key}"},
        body={"profile_id": "fast-preset"},
    )
    assert code == 200 and sres["startup_profile"] == "fast-preset"

    # 5. Google web session requires CSRF on mutations, succeeds with valid CSRF
    sess_tok, csrf = app.sessions.create("owner@example.com", "Owner")
    code, _ = _req(
        f"{base}/api/settings",
        method="PATCH",
        headers={"Cookie": f"somoman_session={sess_tok}"},
        body={"min_free_gb": 2.5},
    )
    assert code == 403  # missing CSRF

    code, res = _req(
        f"{base}/api/settings",
        method="PATCH",
        headers={"Cookie": f"somoman_session={sess_tok}", "X-Somoman-CSRF": csrf},
        body={"min_free_gb": 2.5},
    )
    assert code == 200
    assert res["min_free_gb"] == 2.5

    # 6. Admin key can create and revoke another key
    adm_key = app.keys.create_key("admin", ["keys:admin"])["token"]
    code, created = _req(
        f"{base}/api/keys",
        method="POST",
        headers={"Authorization": f"Bearer {adm_key}"},
        body={"name": "temp", "scopes": ["models:read"]},
    )
    assert code == 201
    kid = created["key"]["id"]
    code, _ = _req(f"{base}/api/keys/{kid}", method="DELETE", headers={"Authorization": f"Bearer {adm_key}"})
    assert code == 200
