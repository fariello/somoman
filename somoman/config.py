"""Configuration loader for somoman."""

from __future__ import annotations

import json
import os
import secrets
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

KNOWN_OAUTH_PROVIDERS = ("google", "github", "microsoft", "facebook")


def normalize_base_path(raw: str) -> str:
    p = "/" + (raw or "").strip().strip("/")
    return "" if p == "/" else p


def expand_path(raw: str) -> Path:
    return Path(os.path.expanduser(raw)).resolve()


@dataclass
class OAuthProviderConfig:
    enabled: bool = False
    client_id: str = ""
    client_secret: str = ""
    allowed_emails: list[str] = field(default_factory=list)
    allowed_usernames: list[str] = field(default_factory=list)
    tenant: str = "common"  # Used by Microsoft OAuth

    def is_configured(self, fallback_email: str = "") -> bool:
        has_creds = bool(self.client_id.strip() and self.client_secret.strip())
        has_allow = bool(self.allowed_emails or self.allowed_usernames or fallback_email.strip())
        return has_creds and has_allow


@dataclass
class AuthConfig:
    web_mode: str = "oauth"  # "oauth" (or legacy "google") or "none"
    require_api_key: bool = True
    session_ttl_hours: int = 168
    cookie_secure: bool = False
    session_secret: str = ""
    # Single-user owner email shared by all enabled OAuth providers unless overridden per provider
    allowed_email: str = ""
    providers: dict[str, OAuthProviderConfig] = field(
        default_factory=lambda: {"google": OAuthProviderConfig(enabled=True)}
    )

    @property
    def google(self) -> OAuthProviderConfig:
        return self.providers.setdefault("google", OAuthProviderConfig(enabled=True))

    def enabled_provider_names(self) -> list[str]:
        return [name for name, p in self.providers.items() if p.enabled]


@dataclass
class NetworkConfig:
    allow_cidrs: list[str] = field(default_factory=lambda: ["127.0.0.1/32", "::1/128", "192.168.1.0/24"])
    deny_ips: list[str] = field(default_factory=lambda: ["192.168.1.1"])
    trusted_proxies: list[str] = field(default_factory=lambda: ["127.0.0.1", "::1"])


@dataclass
class StorageConfig:
    models_dir: Path = field(default_factory=lambda: Path("/supafast/models"))
    min_free_gb: float = 1.0


@dataclass
class LlamaCppRunnerConfig:
    binary: Path = field(default_factory=lambda: expand_path("~/tools/llama.cpp/llama-b12755/llama-server"))
    lib_dir: Path = field(default_factory=lambda: expand_path("~/tools/llama.cpp/llama-b12755"))
    default_port: int = 8080


@dataclass
class ColibriRunnerConfig:
    launcher: Path = field(default_factory=lambda: expand_path("~/VC/colibri/c/coli"))
    c_dir: Path = field(default_factory=lambda: expand_path("~/VC/colibri/c"))
    python: str = field(default_factory=lambda: str(expand_path("~/venv/p3.14/bin/python3")))
    default_port: int = 8000


@dataclass
class RunnersConfig:
    llama_cpp: LlamaCppRunnerConfig = field(default_factory=LlamaCppRunnerConfig)
    colibri: ColibriRunnerConfig = field(default_factory=ColibriRunnerConfig)


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8888
    base_path: str = "/internal/models"
    public_origin: str = ""
    data_dir: Path = field(default_factory=lambda: expand_path("~/.local/share/somoman"))


@dataclass
class Config:
    server: ServerConfig = field(default_factory=ServerConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    runners: RunnersConfig = field(default_factory=RunnersConfig)
    auth: AuthConfig = field(default_factory=AuthConfig)
    config_path: Path | None = None

    def ensure_dirs(self) -> None:
        self.server.data_dir.mkdir(parents=True, exist_ok=True)
        (self.server.data_dir / "logs").mkdir(parents=True, exist_ok=True)

    def resolve_session_secret(self) -> bytes:
        if self.auth.session_secret.strip():
            return self.auth.session_secret.strip().encode("utf-8")
        self.ensure_dirs()
        secret_file = self.server.data_dir / ".session_secret"
        if secret_file.is_file():
            val = secret_file.read_text(encoding="utf-8").strip()
            if val:
                return val.encode("utf-8")
        new_secret = secrets.token_hex(32)
        secret_file.write_text(new_secret + "\n", encoding="utf-8")
        try:
            os.chmod(secret_file, 0o600)
        except OSError:
            pass
        return new_secret.encode("utf-8")

    @property
    def runtime_settings_file(self) -> Path:
        return self.server.data_dir / "settings.json"

    def load_runtime_overrides(self) -> None:
        if not self.runtime_settings_file.is_file():
            return
        try:
            data = json.loads(self.runtime_settings_file.read_text(encoding="utf-8"))
        except Exception:
            return
        if "min_free_gb" in data:
            val = float(data["min_free_gb"])
            if val >= 0.0:
                self.storage.min_free_gb = val

    def save_runtime_overrides(self, updates: dict[str, Any]) -> dict[str, Any]:
        self.ensure_dirs()
        cur: dict[str, Any] = {}
        if self.runtime_settings_file.is_file():
            try:
                cur = json.loads(self.runtime_settings_file.read_text(encoding="utf-8"))
            except Exception:
                cur = {}
        if "min_free_gb" in updates:
            val = float(updates["min_free_gb"])
            if val < 0.0 or val > 100000.0:
                raise ValueError("min_free_gb must be >= 0")
            self.storage.min_free_gb = val
            cur["min_free_gb"] = val
        tmp = self.runtime_settings_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.runtime_settings_file)
        return {"min_free_gb": self.storage.min_free_gb}


def _parse_provider_section(raw: dict[str, Any], default_enabled: bool = True) -> OAuthProviderConfig:
    emails: list[str] = []
    if raw.get("allowed_email"):
        emails.append(str(raw["allowed_email"]).strip().lower())
    for e in raw.get("allowed_emails") or []:
        ce = str(e).strip().lower()
        if ce and ce not in emails:
            emails.append(ce)

    usernames: list[str] = []
    if raw.get("allowed_username"):
        usernames.append(str(raw["allowed_username"]).strip().lower())
    for u in raw.get("allowed_usernames") or []:
        cu = str(u).strip().lower()
        if cu and cu not in usernames:
            usernames.append(cu)

    return OAuthProviderConfig(
        enabled=bool(raw.get("enabled", default_enabled)),
        client_id=str(raw.get("client_id") or "").strip(),
        client_secret=str(raw.get("client_secret") or "").strip(),
        allowed_emails=emails,
        allowed_usernames=usernames,
        tenant=str(raw.get("tenant") or "common").strip() or "common",
    )


def _apply_dict(cfg: Config, raw: dict[str, Any]) -> None:
    srv = raw.get("server") or {}
    if "host" in srv: cfg.server.host = str(srv["host"])
    if "port" in srv: cfg.server.port = int(srv["port"])
    if "base_path" in srv: cfg.server.base_path = normalize_base_path(str(srv["base_path"]))
    if "public_origin" in srv: cfg.server.public_origin = str(srv["public_origin"]).rstrip("/")
    if "data_dir" in srv: cfg.server.data_dir = expand_path(str(srv["data_dir"]))

    net = raw.get("network") or {}
    if "allow_cidrs" in net: cfg.network.allow_cidrs = [str(x) for x in net["allow_cidrs"]]
    if "deny_ips" in net: cfg.network.deny_ips = [str(x) for x in net["deny_ips"]]
    if "trusted_proxies" in net: cfg.network.trusted_proxies = [str(x) for x in net["trusted_proxies"]]

    st = raw.get("storage") or {}
    if "models_dir" in st: cfg.storage.models_dir = expand_path(str(st["models_dir"]))
    if "min_free_gb" in st: cfg.storage.min_free_gb = max(0.0, float(st["min_free_gb"]))

    runners = raw.get("runners") or {}
    lc = runners.get("llama_cpp") or {}
    if "binary" in lc: cfg.runners.llama_cpp.binary = expand_path(str(lc["binary"]))
    if "lib_dir" in lc: cfg.runners.llama_cpp.lib_dir = expand_path(str(lc["lib_dir"]))
    if "default_port" in lc: cfg.runners.llama_cpp.default_port = int(lc["default_port"])

    cb = runners.get("colibri") or {}
    if "launcher" in cb: cfg.runners.colibri.launcher = expand_path(str(cb["launcher"]))
    if "c_dir" in cb: cfg.runners.colibri.c_dir = expand_path(str(cb["c_dir"]))
    if "python" in cb: cfg.runners.colibri.python = str(expand_path(str(cb["python"])))
    if "default_port" in cb: cfg.runners.colibri.default_port = int(cb["default_port"])

    au = raw.get("auth") or {}
    if "web_mode" in au:
        wm = str(au["web_mode"]).strip().lower()
        if wm == "google":
            wm = "oauth"
        if wm not in ("oauth", "none"):
            raise ValueError("auth.web_mode must be 'oauth' (or 'google') or 'none'")
        cfg.auth.web_mode = wm
    if "require_api_key" in au: cfg.auth.require_api_key = bool(au["require_api_key"])
    if "session_ttl_hours" in au: cfg.auth.session_ttl_hours = max(1, int(au["session_ttl_hours"]))
    if "cookie_secure" in au: cfg.auth.cookie_secure = bool(au["cookie_secure"])
    if "session_secret" in au: cfg.auth.session_secret = str(au["session_secret"])
    if "allowed_email" in au: cfg.auth.allowed_email = str(au["allowed_email"]).strip().lower()

    # Load pluggable [auth.providers.<name>] sections
    provs_raw = au.get("providers") or {}
    if provs_raw:
        cfg.auth.providers = {}
        for pname, pcfg in provs_raw.items():
            if isinstance(pcfg, dict):
                cfg.auth.providers[pname.strip().lower()] = _parse_provider_section(pcfg, default_enabled=True)

    # Backwards-compatible shorthand [auth.google], [auth.github], [auth.microsoft], [auth.facebook]
    for pname in KNOWN_OAUTH_PROVIDERS:
        if pname in au and isinstance(au[pname], dict):
            cfg.auth.providers[pname] = _parse_provider_section(au[pname], default_enabled=True)


def load_config(path: str | Path | None = None) -> Config:
    cfg = Config()
    chosen: Path | None = None
    if path:
        chosen = expand_path(str(path))
    elif os.environ.get("SOMOMAN_CONFIG"):
        chosen = expand_path(os.environ["SOMOMAN_CONFIG"])
    else:
        for cand in (Path.cwd() / "config.toml", expand_path("~/.config/somoman/config.toml")):
            if cand.is_file():
                chosen = cand
                break

    if chosen is not None:
        if not chosen.is_file():
            raise FileNotFoundError(f"Config file not found: {chosen}")
        with open(chosen, "rb") as f:
            raw = tomllib.load(f)
        _apply_dict(cfg, raw)
        cfg.config_path = chosen

    # Environment overrides
    if os.environ.get("SOMOMAN_HOST"): cfg.server.host = os.environ["SOMOMAN_HOST"]
    if os.environ.get("SOMOMAN_PORT"): cfg.server.port = int(os.environ["SOMOMAN_PORT"])
    if os.environ.get("SOMOMAN_BASE_PATH") is not None:
        cfg.server.base_path = normalize_base_path(os.environ["SOMOMAN_BASE_PATH"])
    if os.environ.get("SOMOMAN_PUBLIC_ORIGIN"):
        cfg.server.public_origin = os.environ["SOMOMAN_PUBLIC_ORIGIN"].rstrip("/")
    if os.environ.get("SOMOMAN_MODELS_DIR"):
        cfg.storage.models_dir = expand_path(os.environ["SOMOMAN_MODELS_DIR"])
    if os.environ.get("SOMOMAN_MIN_FREE_GB"):
        cfg.storage.min_free_gb = max(0.0, float(os.environ["SOMOMAN_MIN_FREE_GB"]))
    if os.environ.get("SOMOMAN_WEB_AUTH"):
        wm = os.environ["SOMOMAN_WEB_AUTH"].strip().lower()
        cfg.auth.web_mode = "oauth" if wm == "google" else wm
    if os.environ.get("SOMOMAN_ALLOWED_EMAIL"):
        cfg.auth.allowed_email = os.environ["SOMOMAN_ALLOWED_EMAIL"].strip().lower()

    for pname in KNOWN_OAUTH_PROVIDERS:
        up = pname.upper()
        cid = os.environ.get(f"SOMOMAN_{up}_CLIENT_ID")
        csec = os.environ.get(f"SOMOMAN_{up}_CLIENT_SECRET")
        aem = os.environ.get(f"SOMOMAN_{up}_ALLOWED_EMAIL")
        aun = os.environ.get(f"SOMOMAN_{up}_ALLOWED_USERNAME")
        if cid or csec or aem or aun:
            pcfg = cfg.auth.providers.setdefault(pname, OAuthProviderConfig(enabled=True))
            pcfg.enabled = True
            if cid: pcfg.client_id = cid.strip()
            if csec: pcfg.client_secret = csec.strip()
            if aem and aem.strip().lower() not in pcfg.allowed_emails:
                pcfg.allowed_emails.append(aem.strip().lower())
            if aun and aun.strip().lower() not in pcfg.allowed_usernames:
                pcfg.allowed_usernames.append(aun.strip().lower())

    cfg.ensure_dirs()
    cfg.load_runtime_overrides()
    return cfg
