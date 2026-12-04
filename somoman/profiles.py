"""Named model profiles and per-model defaults store."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any


def slugify_name(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "-", name.strip()).strip("-").lower()
    if not s:
        raise ValueError("Profile name must contain letters or digits")
    if len(s) > 80:
        raise ValueError("Profile name must be 80 characters or fewer")
    return s


class ProfileStore:
    """Thread-safe JSON store for named model profiles and per-model defaults."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self._data: dict[str, Any] = {"profiles": {}, "defaults": {}, "startup_profile": None}
        self._load()

    def _load(self) -> None:
        if self.path.is_file():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._data["profiles"] = dict(raw.get("profiles") or {})
                    self._data["defaults"] = dict(raw.get("defaults") or {})
                    self._data["startup_profile"] = raw.get("startup_profile") or None
            except Exception:
                pass

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def list_all(self) -> dict[str, Any]:
        with self.lock:
            defaults = dict(self._data["defaults"])
            startup = self._data.get("startup_profile")
            items = []
            for pid, prof in sorted(self._data["profiles"].items()):
                item = dict(prof)
                item["id"] = pid
                item["is_default"] = defaults.get(prof["model_id"]) == pid
                item["is_startup"] = startup == pid
                items.append(item)
            return {"profiles": items, "defaults": defaults, "startup_profile": startup}

    def get(self, profile_id: str) -> dict[str, Any] | None:
        with self.lock:
            pid = slugify_name(profile_id)
            prof = self._data["profiles"].get(pid)
            if not prof:
                return None
            out = dict(prof)
            out["id"] = pid
            out["is_default"] = self._data["defaults"].get(prof["model_id"]) == pid
            out["is_startup"] = self._data.get("startup_profile") == pid
            return out

    def get_startup_profile(self) -> dict[str, Any] | None:
        with self.lock:
            pid = self._data.get("startup_profile")
            if not pid:
                return None
            prof = self._data["profiles"].get(pid)
            if not prof:
                return None
            out = dict(prof)
            out["id"] = pid
            out["is_default"] = self._data["defaults"].get(prof["model_id"]) == pid
            out["is_startup"] = True
            return out

    def set_startup_profile(self, profile_id: str | None) -> dict[str, Any]:
        with self.lock:
            if profile_id is None or str(profile_id).strip() == "":
                self._data["startup_profile"] = None
                self._save_locked()
                return {"startup_profile": None}
            pid = slugify_name(profile_id)
            if pid not in self._data["profiles"]:
                raise ValueError(f"Profile not found: {profile_id}")
            self._data["startup_profile"] = pid
            self._save_locked()
            return {"startup_profile": pid}

    def get_default_for_model(self, model_id: str) -> dict[str, Any] | None:
        with self.lock:
            pid = self._data["defaults"].get(model_id)
            if not pid:
                return None
            prof = self._data["profiles"].get(pid)
            if not prof:
                return None
            out = dict(prof)
            out["id"] = pid
            out["is_default"] = True
            return out

    def upsert(
        self,
        *,
        model_id: str,
        params: dict[str, Any],
        name: str | None = None,
        description: str = "",
        set_default: bool = False,
        set_startup: bool = False,
    ) -> dict[str, Any]:
        if not model_id or not isinstance(model_id, str):
            raise ValueError("model_id is required")
        if not isinstance(params, dict):
            raise ValueError("params must be an object")
        display_name = (name or "").strip() or f"{model_id.split('/')[-1]}-default"
        pid = slugify_name(display_name)
        now = time.time()

        with self.lock:
            existing = self._data["profiles"].get(pid)
            rec = {
                "name": display_name,
                "model_id": model_id,
                "description": str(description or "").strip(),
                "params": dict(params),
                "created_at": existing["created_at"] if existing else now,
                "updated_at": now,
            }
            self._data["profiles"][pid] = rec
            if set_default:
                self._data["defaults"][model_id] = pid
            if set_startup:
                self._data["startup_profile"] = pid
            self._save_locked()
            out = dict(rec)
            out["id"] = pid
            out["is_default"] = self._data["defaults"].get(model_id) == pid
            out["is_startup"] = self._data.get("startup_profile") == pid
            return out

    def set_default(self, model_id: str, profile_id: str | None) -> dict[str, Any]:
        with self.lock:
            if profile_id is None or str(profile_id).strip() == "":
                self._data["defaults"].pop(model_id, None)
                self._save_locked()
                return {"model_id": model_id, "default_profile": None}
            pid = slugify_name(profile_id)
            prof = self._data["profiles"].get(pid)
            if not prof:
                raise ValueError(f"Profile not found: {profile_id}")
            if prof["model_id"] != model_id:
                raise ValueError(f"Profile '{pid}' belongs to {prof['model_id']}, not {model_id}")
            self._data["defaults"][model_id] = pid
            self._save_locked()
            return {"model_id": model_id, "default_profile": pid}

    def delete(self, profile_id: str) -> bool:
        pid = slugify_name(profile_id)
        with self.lock:
            prof = self._data["profiles"].pop(pid, None)
            if not prof:
                return False
            for mid, dpid in list(self._data["defaults"].items()):
                if dpid == pid:
                    del self._data["defaults"][mid]
            if self._data.get("startup_profile") == pid:
                self._data["startup_profile"] = None
            self._save_locked()
            return True
