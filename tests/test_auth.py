"""Tests for IP ACL, signed sessions, and scoped API keys."""

from __future__ import annotations

from pathlib import Path
import pytest

from somoman.auth import ApiKeyStore, IpAccessControl, OAuthIdentity, OAuthManager, PROVIDER_REGISTRY, SessionManager
from somoman.config import Config, OAuthProviderConfig


def test_ip_acl_blocks_router_and_allows_lan() -> None:
    acl = IpAccessControl(
        allow_cidrs=["127.0.0.1/32", "::1/128", "192.168.1.0/24"],
        deny_ips=["192.168.1.1"],
        trusted_proxies=["127.0.0.1", "::1"],
    )
    assert acl.is_allowed("127.0.0.1") is True
    assert acl.is_allowed("::1") is True
    assert acl.is_allowed("192.168.1.6") is True
    assert acl.is_allowed("192.168.1.99") is True
    assert acl.is_allowed("::ffff:192.168.1.99") is True
    assert acl.is_allowed("192.168.1.1") is False
    assert acl.is_allowed("::ffff:192.168.1.1") is False
    assert acl.is_allowed("192.168.2.5") is False
    assert acl.is_allowed("10.0.0.2") is False

    # Proxy headers trusted only from localhost
    assert acl.effective_ip("127.0.0.1", {"X-Real-IP": "192.168.1.1"}) == "192.168.1.1"
    assert acl.effective_ip("192.168.1.1", {"X-Real-IP": "192.168.1.99"}) == "192.168.1.1"


def test_session_sign_and_verify() -> None:
    sm = SessionManager(b"test-secret-bytes", ttl_seconds=3600)
    token, csrf = sm.create("owner@example.com", "Owner")
    sess = sm.verify(token)
    assert sess is not None
    assert sess["email"] == "owner@example.com"
    assert sess["csrf"] == csrf
    assert sm.verify(token + "tampered") is None


def test_scoped_api_keys(tmp_path: Path) -> None:
    store = ApiKeyStore(tmp_path / "keys.json")
    created = store.create_key("ci-reader", ["models:read", "models:profiles"])
    tok = created["token"]
    assert tok.startswith("smm_")

    principal = store.verify_bearer(tok)
    assert principal is not None
    assert principal.has_scope("models:read") is True
    assert principal.has_scope("models:profiles") is True
    assert principal.has_scope("models:run") is False
    assert principal.has_scope("keys:admin") is False

    # Revoke blocks future verification
    assert store.revoke_key(created["id"]) is True
    assert store.verify_bearer(tok) is None

    # Unknown scope rejected
    with pytest.raises(ValueError):
        store.create_key("bad", ["nope:scope"])


def test_pluggable_oauth_providers_google_github_microsoft_facebook() -> None:
    assert set(("google", "github", "microsoft", "facebook")).issubset(PROVIDER_REGISTRY.keys())

    cfg = Config()
    cfg.auth.allowed_email = "owner@example.com"
    cfg.auth.providers = {
        "google": OAuthProviderConfig(enabled=True, client_id="g-id", client_secret="g-sec"),
        "github": OAuthProviderConfig(enabled=True, client_id="gh-id", client_secret="gh-sec", allowed_usernames=["myhandle"]),
        "microsoft": OAuthProviderConfig(enabled=True, client_id="ms-id", client_secret="ms-sec", tenant="consumers"),
        "facebook": OAuthProviderConfig(enabled=True, client_id="fb-id", client_secret="fb-sec"),
    }
    mgr = OAuthManager(cfg)

    desc = mgr.describe_providers("https://msi.nt.fariel.com", "/internal/models")
    assert [d["id"] for d in desc] == ["google", "github", "microsoft", "facebook"]
    assert all(d["configured"] for d in desc)

    # Start login URLs build cleanly for each provider
    g_url = mgr.start_login("google", "https://msi.nt.fariel.com/internal/models/auth/google/callback")
    assert "accounts.google.com" in g_url and "code_challenge_method=S256" in g_url
    gh_url = mgr.start_login("github", "https://msi.nt.fariel.com/internal/models/auth/github/callback")
    assert "github.com/login/oauth/authorize" in gh_url
    ms_url = mgr.start_login("microsoft", "https://msi.nt.fariel.com/internal/models/auth/microsoft/callback")
    assert "login.microsoftonline.com/consumers/oauth2/v2.0/authorize" in ms_url
    fb_url = mgr.start_login("facebook", "https://msi.nt.fariel.com/internal/models/auth/facebook/callback")
    assert "facebook.com" in fb_url

    # Single-user authorization checks verified email and GitHub username
    ok_id = OAuthIdentity(provider="google", email="owner@example.com", email_verified=True)
    assert mgr.authorize_identity(ok_id, cfg.auth.providers["google"]).email == "owner@example.com"

    gh_user_ok = OAuthIdentity(provider="github", email="", email_verified=False, username="myhandle")
    assert mgr.authorize_identity(gh_user_ok, cfg.auth.providers["github"]).username == "myhandle"

    intruder = OAuthIdentity(provider="google", email="other@example.com", email_verified=True)
    with pytest.raises(PermissionError):
        mgr.authorize_identity(intruder, cfg.auth.providers["google"])

    unverified = OAuthIdentity(provider="google", email="owner@example.com", email_verified=False)
    with pytest.raises(PermissionError):
        mgr.authorize_identity(unverified, cfg.auth.providers["google"])
