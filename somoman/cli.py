"""Command-line interface for somoman."""

from __future__ import annotations

import argparse
import json
import sys
import threading

from .auth import ALL_SCOPES, ApiKeyStore
from .config import load_config, normalize_base_path
from .discovery import discover_models
from .hardware import get_hardware_snapshot
from .server import create_server


def main(argv: list[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", "-c", default=None, help="Path to config.toml")

    ap = argparse.ArgumentParser(
        prog="somoman",
        description="Solo Model Manager — single-user local LLM manager",
        parents=[common],
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="Run the somoman web & API server", parents=[common])
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument("--base-path", default=None)

    p_check = sub.add_parser("check", help="Print resolved config, hardware, and discovered models", parents=[common])
    p_check.add_argument("--json", action="store_true")

    p_key = sub.add_parser("key", help="Manage scoped API keys", parents=[common])
    key_sub = p_key.add_subparsers(dest="key_cmd", required=True)
    p_kc = key_sub.add_parser("create", help="Create a new scoped API key", parents=[common])
    p_kc.add_argument("--name", required=True, help="Human-readable label for the key")
    p_kc.add_argument(
        "--scopes",
        required=True,
        help=f"Comma-separated scopes ({', '.join(ALL_SCOPES)}, or *)",
    )
    key_sub.add_parser("list", help="List existing API keys", parents=[common])
    p_kr = key_sub.add_parser("revoke", help="Revoke an API key by ID", parents=[common])
    p_kr.add_argument("key_id")

    args = ap.parse_args(argv)
    cfg = load_config(args.config)

    if args.cmd == "serve":
        if args.host:
            cfg.server.host = args.host
        if args.port:
            cfg.server.port = args.port
        if args.base_path is not None:
            cfg.server.base_path = normalize_base_path(args.base_path)
        httpd, app = create_server(cfg)
        print(
            f"somoman listening on http://{cfg.server.host}:{cfg.server.port}{cfg.server.base_path}/ "
            f"(web_auth={cfg.auth.web_mode}, api_key_required={cfg.auth.require_api_key}, "
            f"models_dir={cfg.storage.models_dir}, min_free_gb={cfg.storage.min_free_gb})",
            flush=True,
        )
        threading.Thread(target=app.auto_start_default, daemon=True).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.server_close()
        return 0

    if args.cmd == "check":
        info = {
            "config_path": str(cfg.config_path) if cfg.config_path else None,
            "server": {
                "host": cfg.server.host,
                "port": cfg.server.port,
                "base_path": cfg.server.base_path,
                "data_dir": str(cfg.server.data_dir),
            },
            "auth": {
                "web_mode": cfg.auth.web_mode,
                "enabled_providers": cfg.auth.enabled_provider_names(),
                "configured_providers": [
                    name for name, p in cfg.auth.providers.items()
                    if p.enabled and p.is_configured(cfg.auth.allowed_email)
                ],
                "require_api_key": cfg.auth.require_api_key,
            },
            "hardware": get_hardware_snapshot(cfg.storage.models_dir, cfg.storage.min_free_gb),
            "models": discover_models(cfg),
        }
        if args.json:
            print(json.dumps(info, indent=2))
        else:
            print(f"Config:   {info['config_path'] or '(defaults)'}")
            print(f"Models:   {len(info['models'])} found in {cfg.storage.models_dir} (min_free_gb={cfg.storage.min_free_gb})")
            print(f"GPUs:     {len(info['hardware']['gpus'])} detected" + (f" ({info['hardware']['gpu_warning']})" if info["hardware"].get("gpu_warning") else ""))
            print(f"Web Auth: {cfg.auth.web_mode} (enabled={info['auth']['enabled_providers']}, configured={info['auth']['configured_providers']})")
            print(f"API Auth: require_api_key={cfg.auth.require_api_key}")
        return 0

    if args.cmd == "key":
        store = ApiKeyStore(cfg.server.data_dir / "api_keys.json")
        if args.key_cmd == "create":
            scopes = [s.strip() for s in args.scopes.split(",") if s.strip()]
            key = store.create_key(args.name, scopes)
            print(json.dumps(key, indent=2))
            print("\nSave this token now — it will not be shown again.", file=sys.stderr)
            return 0
        if args.key_cmd == "list":
            print(json.dumps(store.list_keys(), indent=2))
            return 0
        if args.key_cmd == "revoke":
            ok = store.revoke_key(args.key_id)
            if not ok:
                print(f"Key not found: {args.key_id}", file=sys.stderr)
                return 1
            print(f"Revoked key {args.key_id}")
            return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
