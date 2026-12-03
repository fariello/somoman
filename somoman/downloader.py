"""Hugging Face model inspector and downloader with strict free-space enforcement."""

from __future__ import annotations

import os
import re
import secrets
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from .config import Config
from .hardware import get_disk_usage

CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB streaming chunks


class InsufficientSpaceError(ValueError):
    """Raised when a download would breach storage.min_free_gb."""


def _safe_subdir_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", raw.strip()).strip(".-")
    if not cleaned or cleaned in (".", ".."):
        raise ValueError("Invalid target folder name")
    return cleaned


def _safe_rel_path(rel: str) -> Path:
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"Unsafe file path in repository: {rel}")
    return p


def _hf_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    try:
        from huggingface_hub import get_token  # type: ignore
        tok = get_token()
        if tok:
            return tok
    except Exception:
        pass
    return None


def inspect_hf_repo(repo_id: str, cfg: Config) -> dict[str, Any]:
    """Fetch file listing and byte sizes from Hugging Face Hub and check disk fit."""
    repo_id = (repo_id or "").strip()
    if not re.match(r"^[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+$", repo_id):
        raise ValueError("Repository must be in 'owner/repo-name' format")

    from huggingface_hub import HfApi  # type: ignore

    api = HfApi(token=_hf_token())
    info = api.model_info(repo_id, files_metadata=True)
    files: list[dict[str, Any]] = []
    total_bytes = 0
    for s in info.siblings or []:
        sz = int(s.size or 0)
        total_bytes += sz
        files.append({
            "filename": s.rfilename,
            "size_bytes": sz,
            "size_gb": round(sz / (1024**3), 3),
        })

    disk = get_disk_usage(cfg.storage.models_dir)
    min_free_bytes = int(cfg.storage.min_free_gb * (1024**3))
    usable_bytes = max(0, disk["free_bytes"] - min_free_bytes)

    return {
        "repo_id": repo_id,
        "suggested_dir": _safe_subdir_name(repo_id.split("/")[-1]),
        "files": files,
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / (1024**3), 2),
        "disk_free_bytes": disk["free_bytes"],
        "disk_free_gb": disk["free_gb"],
        "min_free_gb": cfg.storage.min_free_gb,
        "usable_bytes": usable_bytes,
        "usable_gb": round(usable_bytes / (1024**3), 2),
        "fits_all": total_bytes <= usable_bytes,
    }


class DownloadManager:
    """Manages resumable background model downloads while enforcing storage.min_free_gb."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def check_space(self, needed_bytes: int) -> dict[str, Any]:
        disk = get_disk_usage(self.cfg.storage.models_dir)
        min_free_bytes = int(self.cfg.storage.min_free_gb * (1024**3))
        remaining_after = disk["free_bytes"] - needed_bytes
        if remaining_after < min_free_bytes:
            need_gb = needed_bytes / (1024**3)
            avail_gb = max(0, disk["free_bytes"] - min_free_bytes) / (1024**3)
            raise InsufficientSpaceError(
                f"Not enough free disk space in {self.cfg.storage.models_dir}: "
                f"download needs {need_gb:.2f} GiB, only {avail_gb:.2f} GiB is available "
                f"while keeping the required {self.cfg.storage.min_free_gb:.2f} GiB free reserve."
            )
        return disk

    def start_download(
        self,
        *,
        repo_id: str,
        files: list[str] | None = None,
        target_subdir: str | None = None,
        _file_meta_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if _file_meta_override is not None:
            all_files = _file_meta_override
            suggested = _safe_subdir_name(repo_id.split("/")[-1])
        else:
            meta = inspect_hf_repo(repo_id, self.cfg)
            all_files = meta["files"]
            suggested = meta["suggested_dir"]

        file_map = {f["filename"]: int(f.get("size_bytes") or 0) for f in all_files}
        if files:
            selected: list[tuple[str, int]] = []
            for fn in files:
                if fn not in file_map:
                    raise ValueError(f"File '{fn}' not found in repository '{repo_id}'")
                _safe_rel_path(fn)
                selected.append((fn, file_map[fn]))
        else:
            selected = [(f["filename"], int(f.get("size_bytes") or 0)) for f in all_files]
            for fn, _ in selected:
                _safe_rel_path(fn)

        if not selected:
            raise ValueError("No files selected to download")

        subdir = _safe_subdir_name(target_subdir) if target_subdir else suggested
        dest_root = (self.cfg.storage.models_dir / subdir).resolve()
        models_root = self.cfg.storage.models_dir.resolve()
        if models_root not in dest_root.parents and dest_root != models_root:
            raise ValueError("Target directory escapes models_dir")

        # Compute exact remaining bytes (account for already-complete or partial files)
        total_bytes = 0
        remaining_bytes = 0
        for fn, sz in selected:
            total_bytes += sz
            final_p = dest_root / _safe_rel_path(fn)
            part_p = final_p.with_name(final_p.name + ".part")
            if final_p.is_file() and final_p.stat().st_size == sz and sz > 0:
                continue
            already = part_p.stat().st_size if part_p.is_file() else 0
            remaining_bytes += max(0, sz - already)

        # Reserve bytes for other currently active downloads too
        with self.lock:
            in_flight = sum(
                max(0, j["total_bytes"] - j["downloaded_bytes"])
                for j in self._jobs.values()
                if j["state"] in ("queued", "downloading")
            )
        self.check_space(remaining_bytes + in_flight)

        job_id = f"dl-{secrets.token_hex(4)}"
        cancel_ev = threading.Event()
        job = {
            "id": job_id,
            "repo_id": repo_id,
            "target_dir": str(dest_root),
            "files": [fn for fn, _ in selected],
            "state": "queued",
            "total_bytes": total_bytes,
            "downloaded_bytes": total_bytes - remaining_bytes,
            "current_file": "",
            "speed_mb_s": 0.0,
            "started_at": time.time(),
            "finished_at": None,
            "error": None,
            "_cancel": cancel_ev,
        }
        with self.lock:
            self._jobs[job_id] = job

        t = threading.Thread(
            target=self._run_job,
            args=(job_id, repo_id, dest_root, selected, cancel_ev),
            daemon=True,
        )
        t.start()
        return self._public_job(job)

    def _run_job(
        self,
        job_id: str,
        repo_id: str,
        dest_root: Path,
        selected: list[tuple[str, int]],
        cancel_ev: threading.Event,
    ) -> None:
        token = _hf_token()
        dest_root.mkdir(parents=True, exist_ok=True)
        with self.lock:
            self._jobs[job_id]["state"] = "downloading"

        t_start = time.time()
        session_bytes = 0

        try:
            for fn, expected_size in selected:
                if cancel_ev.is_set():
                    raise InterruptedError("Download cancelled by user")

                rel = _safe_rel_path(fn)
                final_path = dest_root / rel
                part_path = final_path.with_name(final_path.name + ".part")
                final_path.parent.mkdir(parents=True, exist_ok=True)

                with self.lock:
                    self._jobs[job_id]["current_file"] = fn

                if final_path.is_file() and expected_size > 0 and final_path.stat().st_size == expected_size:
                    continue

                offset = part_path.stat().st_size if part_path.is_file() else 0
                if expected_size > 0 and offset > expected_size:
                    part_path.unlink(missing_ok=True)
                    offset = 0

                encoded_fn = urllib.parse.quote(fn, safe="/")
                url = f"https://huggingface.co/{repo_id}/resolve/main/{encoded_fn}"
                headers = {"User-Agent": "somoman/0.1.0"}
                if token:
                    headers["Authorization"] = f"Bearer {token}"
                if offset > 0:
                    headers["Range"] = f"bytes={offset}-"

                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=60) as resp:
                    status = getattr(resp, "status", 200)
                    mode = "ab" if (offset > 0 and status == 206) else "wb"
                    if mode == "wb" and offset > 0:
                        with self.lock:
                            self._jobs[job_id]["downloaded_bytes"] = max(0, self._jobs[job_id]["downloaded_bytes"] - offset)
                        offset = 0

                    with open(part_path, mode) as out_f:
                        while True:
                            if cancel_ev.is_set():
                                raise InterruptedError("Download cancelled by user")

                            # Live free-space watchdog on every chunk
                            disk = get_disk_usage(self.cfg.storage.models_dir)
                            min_free_bytes = int(self.cfg.storage.min_free_gb * (1024**3))
                            if disk["free_bytes"] <= min_free_bytes:
                                raise InsufficientSpaceError(
                                    f"Stopped download: free disk space reached the {self.cfg.storage.min_free_gb:.2f} GiB safety limit."
                                )

                            chunk = resp.read(CHUNK_BYTES)
                            if not chunk:
                                break

                            if disk["free_bytes"] - len(chunk) < min_free_bytes:
                                raise InsufficientSpaceError(
                                    f"Stopped download: writing next chunk would drop free space below {self.cfg.storage.min_free_gb:.2f} GiB."
                                )

                            out_f.write(chunk)
                            session_bytes += len(chunk)
                            elapsed = max(0.05, time.time() - t_start)
                            with self.lock:
                                j = self._jobs[job_id]
                                j["downloaded_bytes"] += len(chunk)
                                j["speed_mb_s"] = round((session_bytes / (1024**2)) / elapsed, 1)

                os.replace(part_path, final_path)

            with self.lock:
                j = self._jobs[job_id]
                j["state"] = "completed"
                j["current_file"] = ""
                j["finished_at"] = time.time()
        except InterruptedError as exc:
            with self.lock:
                j = self._jobs[job_id]
                j["state"] = "cancelled"
                j["error"] = str(exc)
                j["finished_at"] = time.time()
        except Exception as exc:
            with self.lock:
                j = self._jobs[job_id]
                j["state"] = "failed"
                j["error"] = str(exc)
                j["finished_at"] = time.time()

    @staticmethod
    def _public_job(job: dict[str, Any]) -> dict[str, Any]:
        out = {k: v for k, v in job.items() if not k.startswith("_")}
        tot = out.get("total_bytes") or 0
        dl = out.get("downloaded_bytes") or 0
        out["pct"] = round((dl / tot) * 100, 1) if tot > 0 else (100.0 if out["state"] == "completed" else 0.0)
        return out

    def list_jobs(self) -> list[dict[str, Any]]:
        with self.lock:
            return [
                self._public_job(j)
                for j in sorted(self._jobs.values(), key=lambda x: x["started_at"], reverse=True)
            ]

    def cancel_job(self, job_id: str) -> bool:
        with self.lock:
            j = self._jobs.get(job_id)
            if not j:
                return False
            j["_cancel"].set()
            return True
