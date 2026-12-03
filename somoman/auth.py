"""Authentication & authorization: IP ACL, pluggable OAuth2 providers (Google, GitHub, Microsoft, Facebook), signed sessions, and scoped API keys."""

from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Config, OAuthProviderConfig

ALL_SCOPES = (
    "models:read",
    "models:run",
    "models:profiles",
    "models:download",
    "keys:admin",
)


@dataclass
class Principal:
    kind: str  # "oauth_session", "api_key", "local_open"
    subject: str
    scopes: frozenset[str]
    provider: str | None = None
    key_id: str | None = None
    csrf_token: str | None = None

    def has_scope(self, scope: str) -> bool:
        return "*" in self.scopes or scope in self.scopes


class IpAccessControl:
    """Checks client IPs against allow_cidrs and deny_ips, with trusted-proxy header handling."""

    def __init__(self, allow_cidrs: list[str], deny_ips: list[str], trusted_proxies: list[str]) -> None:
        self.allow_nets = [ipaddress.ip_network(c, strict=False) for c in allow_cidrs if c.strip()]
        self.deny_addrs = {self._normalize_ip(ip) for ip in deny_ips if ip.strip()}
        self.trusted_proxies = {self._normalize_ip(ip) for ip in trusted_proxies if ip.strip()}

    @staticmethod
    def _normalize_ip(raw: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
        addr = ipaddress.ip_address(raw.strip())
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            return addr.ipv4_mapped
        return addr

    def effective_ip(self, peer_ip: str, headers: Any) -> str:
        try:
            peer_addr = self._normalize_ip(peer_ip)
        except ValueError:
            return peer_ip
        if peer_addr in self.trusted_proxies:
            real_ip = headers.get("X-Real-IP")
            if real_ip:
                return real_ip.strip()
            xff = headers.get("X-Forwarded-For")
            if xff:
                return xff.split(",")[0].strip()
        return str(peer_addr)

    def is_allowed(self, raw_ip: str) -> bool:
        try:
            addr = self._normalize_ip(raw_ip)
        except ValueError:
            return False
        if addr in self.deny_addrs:
            return False
        if not self.allow_nets:
            return True
        return any(addr.version == net.version and addr in net for net in self.allow_nets)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(s: str) -> bytes:
    pad = "=" * ((4 - len(s) % 4) % 4)
    return base64.urlsafe_b64decode(s + pad)


class SessionManager:
    """Stateless HMAC-SHA256 signed session tokens + CSRF token derivation."""

    def __init__(self, secret: bytes, ttl_seconds: int) -> None:
        self.secret = secret
        self.ttl_seconds = ttl_seconds

    def create(self, email: str, name: str = "", picture: str = "", provider: str = "google") -> tuple[str, str]:
        now = int(time.time())
        sid = secrets.token_hex(16)
        payload = {
            "sid": sid,
            "email": email.lower(),
            "name": name,
            "picture": picture,
            "provider": provider,
            "iat": now,
            "exp": now + self.ttl_seconds,
        }
        raw = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        sig = _b64url_encode(hmac.new(self.secret, raw.encode("ascii"), hashlib.sha256).digest())
        token = f"{raw}.{sig}"
        return token, self.csrf_for_sid(sid)

    def csrf_for_sid(self, sid: str) -> str:
        return _b64url_encode(hmac.new(self.secret, f"csrf:{sid}".encode("utf-8"), hashlib.sha256).digest())

    def verify(self, token: str) -> dict[str, Any] | None:
        if not token or "." not in token:
            return None
        raw, _, sig = token.partition(".")
        expected = _b64url_encode(hmac.new(self.secret, raw.encode("ascii"), hashlib.sha256).digest())
        if not hmac.compare_digest(sig, expected):
            return None
        try:
            payload = json.loads(_b64url_decode(raw).decode("utf-8"))
        except Exception:
            return None
        if not isinstance(payload, dict) or int(payload.get("exp", 0)) < int(time.time()):
            return None
        payload["csrf"] = self.csrf_for_sid(str(payload.get("sid", "")))
        return payload


class ApiKeyStore:
    """Scoped API keys stored SHA-256 hashed on disk."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self._keys: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if self.path.is_file():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._keys = dict(raw.get("keys") or {})
            except Exception:
                pass

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"keys": self._keys}, indent=2) + "\n", encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, self.path)

    @staticmethod
    def _hash_secret(secret_part: str) -> str:
        return hashlib.sha256(secret_part.encode("utf-8")).hexdigest()

    @staticmethod
    def validate_scopes(scopes: list[str]) -> list[str]:
        cleaned: list[str] = []
        for s in scopes:
            s = str(s).strip()
            if s == "*":
                return ["*"]
            if s not in ALL_SCOPES:
                raise ValueError(f"Unknown scope '{s}'. Valid scopes: {', '.join(ALL_SCOPES)}")
            if s not in cleaned:
                cleaned.append(s)
        if not cleaned:
            raise ValueError("At least one scope is required")
        return cleaned

    def create_key(self, name: str, scopes: list[str]) -> dict[str, Any]:
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("Key name is required")
        valid_scopes = self.validate_scopes(scopes)
        key_id = secrets.token_hex(4)
        secret_part = secrets.token_urlsafe(24)
        plaintext = f"smm_{key_id}_{secret_part}"
        now = time.time()
        rec = {
            "id": key_id,
            "name": clean_name,
            "scopes": valid_scopes,
            "hash": self._hash_secret(secret_part),
            "prefix": f"smm_{key_id}_...",
            "created_at": now,
            "last_used_at": None,
            "revoked": False,
        }
        with self.lock:
            self._keys[key_id] = rec
            self._save_locked()
        out = {k: v for k, v in rec.items() if k != "hash"}
        out["token"] = plaintext
        return out

    def list_keys(self) -> list[dict[str, Any]]:
        with self.lock:
            return [
                {k: v for k, v in rec.items() if k != "hash"}
                for rec in sorted(self._keys.values(), key=lambda r: r["created_at"], reverse=True)
            ]

    def revoke_key(self, key_id: str) -> bool:
        with self.lock:
            rec = self._keys.get(key_id)
            if not rec:
                return False
            rec["revoked"] = True
            self._save_locked()
            return True

    def verify_bearer(self, token: str) -> Principal | None:
        if not token or not token.startswith("smm_"):
            return None
        parts = token.split("_", 2)
        if len(parts) != 3:
            return None
        _, key_id, secret_part = parts
        with self.lock:
            rec = self._keys.get(key_id)
            if not rec or rec.get("revoked"):
                return None
            if not hmac.compare_digest(rec["hash"], self._hash_secret(secret_part)):
                return None
            rec["last_used_at"] = time.time()
            self._save_locked()
            return Principal(
                kind="api_key",
                subject=f"key:{rec['name']}",
                scopes=frozenset(rec["scopes"]),
                key_id=key_id,
            )


# ---------- Pluggable OAuth 2.0 Providers (Google, GitHub, Microsoft, Facebook, ...) ----------


@dataclass
class OAuthIdentity:
    provider: str
    email: str
    email_verified: bool
    username: str = ""
    name: str = ""
    picture: str = ""


class OAuthProvider:
    """Base class for pluggable OAuth 2.0 login providers."""

    id: str = ""
    display_name: str = ""
    use_pkce: bool = True
    scope: str = ""

    def authorize_url(self, pcfg: OAuthProviderConfig) -> str:
        raise NotImplementedError

    def token_url(self, pcfg: OAuthProviderConfig) -> str:
        raise NotImplementedError

    def extra_auth_params(self) -> dict[str, str]:
        return {}

    def fetch_identity(self, access_token: str, pcfg: OAuthProviderConfig) -> OAuthIdentity:
        raise NotImplementedError

    @staticmethod
    def _http_json(url: str, *, headers: dict[str, str] | None = None, data: bytes | None = None) -> Any:
        hdrs = {"Accept": "application/json", "User-Agent": "somoman/0.1.0"}
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(url, data=data, headers=hdrs)
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))


class GoogleOAuthProvider(OAuthProvider):
    id = "google"
    display_name = "Google"
    use_pkce = True
    scope = "openid email profile"

    def authorize_url(self, pcfg: OAuthProviderConfig) -> str:
        return "https://accounts.google.com/o/oauth2/v2/auth"

    def token_url(self, pcfg: OAuthProviderConfig) -> str:
        return "https://oauth2.googleapis.com/token"

    def extra_auth_params(self) -> dict[str, str]:
        return {"prompt": "select_account"}

    def fetch_identity(self, access_token: str, pcfg: OAuthProviderConfig) -> OAuthIdentity:
        user = self._http_json(
            "https://openidconnect.googleapis.com/v1/userinfo",
            headers={"Authorization": f"Bearer {access_token}"},
        )
        return OAuthIdentity(
            provider=self.id,
            email=str(user.get("email") or "").strip().lower(),
            email_verified=bool(user.get("email_verified")),
            name=str(user.get("name") or ""),
            picture=str(user.get("picture") or ""),
        )


class GitHubOAuthProvider(OAuthProvider):
    id = "github"
    display_name = "GitHub"
    use_pkce = True
    scope = "read:user user:email"

    def authorize_url(self, pcfg: OAuthProviderConfig) -> str:
        return "https://github.com/login/oauth/authorize"

    def token_url(self, pcfg: OAuthProviderConfig) -> str:
        return "https://github.com/login/oauth/access_token"

    def fetch_identity(self, access_token: str, pcfg: OAuthProviderConfig) -> OAuthIdentity:
        hdrs = {"Authorization": f"Bearer {access_token}"}
        user = self._http_json("https://api.github.com/user", headers=hdrs)
        email = str(user.get("email") or "").strip().lower()
        verified = False
        try:
            emails = self._http_json("https://api.github.com/user/emails", headers=hdrs)
            if isinstance(emails, list):
                primary = next((e for e in emails if e.get("primary") and e.get("verified")), None)
                any_ver = next((e for e in emails if e.get("verified")), None)
                chosen = primary or any_ver
                if chosen:
                    email = str(chosen.get("email") or "").strip().lower()
                    verified = True
        except Exception:
            pass
        return OAuthIdentity(
            provider=self.id,
            email=email,
            email_verified=verified,
            username=str(user.get("login") or "").strip().lower(),
            name=str(user.get("name") or user.get("login") or ""),
            picture=str(user.get("avatar_url") or ""),
        )


class MicrosoftOAuthProvider(OAuthProvider):
    id = "microsoft"
    display_name = "Microsoft"
    use_pkce = True
    scope = "openid email profile User.Read"

    def authorize_url(self, pcfg: OAuthProviderConfig) -> str:
        tenant = urllib.parse.quote(pcfg.tenant or "common")
        return f"https://login.microsoftonline.com/{tenant}/oauth2/v2.0/authorize"

    def token_url(self, pcfg: OAuthProviderConfig) -> str:
        tenant = urllib.parse.quote(pcfg.tenant or "common")
        return f"https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token"

    def extra_auth_params(self) -> dict[str, str]:
        return {"prompt": "select_account"}

    def fetch_identity(self, access_token: str, pcfg: OAuthProviderConfig) -> OAuthIdentity:
        user = self._http_json(
            "https://graph.microsoft.com/v1.0/me",
            headers={"Authorization": f"Bearer {access_token}"},
        )
        email = str(user.get("mail") or user.get("userPrincipalName") or "").strip().lower()
        return OAuthIdentity(
            provider=self.id,
            email=email,
            email_verified=bool(email),
            name=str(user.get("displayName") or email),
        )


class FacebookOAuthProvider(OAuthProvider):
    id = "facebook"
    display_name = "Facebook"
    use_pkce = False
    scope = "email,public_profile"

    def authorize_url(self, pcfg: OAuthProviderConfig) -> str:
        return "https://www.facebook.com/v21.0/dialog/oauth"

    def token_url(self, pcfg: OAuthProviderConfig) -> str:
        return "https://graph.facebook.com/v21.0/oauth/access_token"

    def fetch_identity(self, access_token: str, pcfg: OAuthProviderConfig) -> OAuthIdentity:
        qs = urllib.parse.urlencode({"fields": "id,name,email,picture", "access_token": access_token})
        user = self._http_json(f"https://graph.facebook.com/v21.0/me?{qs}")
        email = str(user.get("email") or "").strip().lower()
        pic = ""
        if isinstance(user.get("picture"), dict):
            pic = str((user["picture"].get("data") or {}).get("url") or "")
        return OAuthIdentity(
            provider=self.id,
            email=email,
            email_verified=bool(email),
            name=str(user.get("name") or email),
            picture=pic,
        )


PROVIDER_REGISTRY: dict[str, OAuthProvider] = {
    "google": GoogleOAuthProvider(),
    "github": GitHubOAuthProvider(),
    "microsoft": MicrosoftOAuthProvider(),
    "facebook": FacebookOAuthProvider(),
}


def register_provider(provider: OAuthProvider) -> None:
    """Register a custom OAuthProvider subclass by id."""
    PROVIDER_REGISTRY[provider.id] = provider


class OAuthManager:
    """Dispatches login/callback flows across any registered OAuthProvider."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.lock = threading.Lock()
        self._pending: dict[str, dict[str, Any]] = {}

    def _prune_locked(self) -> None:
        now = time.time()
        for st in [k for k, v in self._pending.items() if now - v["ts"] > 600]:
            del self._pending[st]

    def get_provider(self, provider_id: str) -> tuple[OAuthProvider, OAuthProviderConfig]:
        pid = provider_id.strip().lower()
        impl = PROVIDER_REGISTRY.get(pid)
        if not impl:
            raise KeyError(f"Unknown OAuth provider: '{provider_id}'")
        pcfg = self.cfg.auth.providers.get(pid)
        if not pcfg or not pcfg.enabled:
            raise ValueError(f"OAuth provider '{impl.display_name}' is not enabled in config.toml")
        return impl, pcfg

    def describe_providers(self, origin: str, base_path: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for pid, pcfg in self.cfg.auth.providers.items():
            if not pcfg.enabled:
                continue
            impl = PROVIDER_REGISTRY.get(pid)
            if not impl:
                continue
            out.append({
                "id": pid,
                "display_name": impl.display_name,
                "configured": pcfg.is_configured(self.cfg.auth.allowed_email),
                "login_path": f"auth/{pid}/login",
                "redirect_uri": f"{origin}{base_path}/auth/{pid}/callback",
            })
        return out

    def start_login(self, provider_id: str, redirect_uri: str) -> str:
        impl, pcfg = self.get_provider(provider_id)
        if not pcfg.is_configured(self.cfg.auth.allowed_email):
            raise ValueError(
                f"{impl.display_name} login is not configured yet "
                f"(set client_id, client_secret, and allowed_email in config.toml)."
            )
        state = secrets.token_urlsafe(24)
        verifier = _b64url_encode(secrets.token_bytes(32)) if impl.use_pkce else ""
        with self.lock:
            self._prune_locked()
            self._pending[state] = {
                "provider": impl.id,
                "verifier": verifier,
                "redirect_uri": redirect_uri,
                "ts": time.time(),
            }

        params = {
            "client_id": pcfg.client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": impl.scope,
            "state": state,
        }
        if impl.use_pkce:
            params["code_challenge"] = _b64url_encode(hashlib.sha256(verifier.encode("ascii")).digest())
            params["code_challenge_method"] = "S256"
        params.update(impl.extra_auth_params())
        return f"{impl.authorize_url(pcfg)}?{urllib.parse.urlencode(params)}"

    def authorize_identity(self, identity: OAuthIdentity, pcfg: OAuthProviderConfig) -> OAuthIdentity:
        """Enforce single-user allowlist across verified emails and/or usernames."""
        allowed_emails = list(pcfg.allowed_emails)
        if self.cfg.auth.allowed_email and self.cfg.auth.allowed_email not in allowed_emails:
            allowed_emails.append(self.cfg.auth.allowed_email)

        email_ok = bool(
            identity.email
            and identity.email_verified
            and any(hmac.compare_digest(identity.email, ae) for ae in allowed_emails)
        )
        user_ok = bool(
            identity.username
            and any(hmac.compare_digest(identity.username, au) for au in pcfg.allowed_usernames)
        )
        if not (email_ok or user_ok):
            who = identity.email or identity.username or "unknown account"
            raise PermissionError(f"{identity.provider.title()} account '{who}' is not authorized for this somoman server.")
        return identity

    def complete_callback(self, provider_id: str, code: str, state: str) -> OAuthIdentity:
        impl, pcfg = self.get_provider(provider_id)
        with self.lock:
            self._prune_locked()
            pending = self._pending.pop(state, None)
        if not pending or pending.get("provider") != impl.id:
            raise ValueError("Login state expired or invalid. Please try signing in again.")

        form = {
            "client_id": pcfg.client_id,
            "client_secret": pcfg.client_secret,
            "code": code,
            "grant_type": "authorization_code",
            "redirect_uri": pending["redirect_uri"],
        }
        if impl.use_pkce and pending.get("verifier"):
            form["code_verifier"] = pending["verifier"]

        try:
            tokens = impl._http_json(
                impl.token_url(pcfg),
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                data=urllib.parse.urlencode(form).encode("utf-8"),
            )
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            raise ValueError(f"{impl.display_name} token exchange failed ({exc.code}): {detail[:200]}") from exc

        access_token = tokens.get("access_token")
        if not access_token:
            raise ValueError(f"{impl.display_name} did not return an access token")

        identity = impl.fetch_identity(access_token, pcfg)
        return self.authorize_identity(identity, pcfg)
