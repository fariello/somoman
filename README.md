# somoman — Solo Model Manager

**somoman** is a lightweight, single-user web interface and scoped REST API for managing local LLM models across one or more GPUs and CPUs.

## Features

- **Single-User by Design:** Zero multi-tenant bloat. Web UI uses **Google Sign-In (OAuth 2.0 + PKCE)** locked to your single verified email address (or `web_mode = "none"` for trusted local-only machines).
- **Scoped API Keys:** Programmatic API access uses SHA-256 hashed Bearer tokens (`smm_...`) with granular scopes:
  - `models:read` — list installed models, hardware telemetry, running instances, profiles, logs
  - `models:run` — load, switch, or stop model instances
  - `models:profiles` — create, update, delete named profiles and set per-model defaults
  - `models:download` — inspect Hugging Face repos and download/install models
  - `keys:admin` — create, list, and revoke API keys; change storage safety limits
- **Multi-GPU & CPU Placement:** Auto-detects all GPUs and CPU cores; load a model on `gpu:0`, `gpu:1`, `all` GPUs, or `cpu`, in either exclusive mode (replace current model) or multi-instance mode (different GPUs/ports simultaneously).
- **Named Profiles & Defaults:** Save parameter presets (such as `--parallel`, `--ctx-size`, KV cache precision, vision `mmproj`, sampling settings) by name and mark any profile as a model's default.
- **Safe Model Downloader:** Inspect Hugging Face repos before downloading, pick individual files, and enforce a configurable **minimum free disk space guard** (`min_free_gb`, default `1.0 GiB`) both pre-flight and continuously during download.
- **Plain-English UI Guidance:** Every setting, checkbox, and dropdown option includes a floating plain-English (ASD-STE100-style) explanation popup with live memory math.
- **Reverse-Proxy Friendly:** Supports any `--base-path` (e.g. `/internal/models`) and IP allow/deny lists (`192.168.1.0/24` minus `192.168.1.1`).

## Quick Start

```bash
pip install -e .
cp config.example.toml ~/.config/somoman/config.toml
# Edit ~/.config/somoman/config.toml (set models_dir, Google OAuth credentials, allowed_email)
somoman check
somoman serve --config ~/.config/somoman/config.toml
```

### Creating Scoped API Keys from CLI

```bash
# Read + load/switch models only (cannot download or manage keys)
somoman key create --name agent-runner --scopes models:read,models:run

# List & revoke keys
somoman key list
somoman key revoke <key_id>
```

### Example API Calls

```bash
# List installed models
curl -H "Authorization: Bearer smm_..." \
  http://127.0.0.1:8888/internal/models/api/models

# Load a model using a named profile
curl -X POST -H "Authorization: Bearer smm_..." \
  -H "Content-Type: application/json" \
  -d '{"profile": "fast-16-slots", "exclusive": true}' \
  http://127.0.0.1:8888/internal/models/api/instances/start

# Download specific GGUF files (enforces min_free_gb)
curl -X POST -H "Authorization: Bearer smm_..." \
  -H "Content-Type: application/json" \
  -d '{"repo_id": "HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive", "files": ["Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q8_0.gguf"]}' \
  http://127.0.0.1:8888/internal/models/api/downloads
```

## OAuth Web Login Setup (Google, GitHub, Microsoft, Facebook)

`somoman` uses a pluggable OAuth 2.0 provider registry locked to your single owner email (and/or GitHub username). Google is enabled by default; GitHub, Microsoft, and Facebook are built in and ready to enable in `config.toml` under `[auth.providers.<name>]`.

For any enabled provider, register the callback URL:
`https://<your-host><base_path>/auth/<provider>/callback`

- **Google:** `.../auth/google/callback` (PKCE S256)
- **GitHub:** `.../auth/github/callback` (PKCE S256; matches verified email or `allowed_usernames`)
- **Microsoft:** `.../auth/microsoft/callback` (PKCE S256; supports personal & Entra `tenant`)
- **Facebook:** `.../auth/facebook/callback`

*(Note: OAuth providers generally require HTTPS for non-localhost domains; `http://localhost:...` works for local testing.)*

## Running Tests

```bash
pip install -e ".[dev]"
pytest
```
