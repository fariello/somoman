"""Tests for download free-space guard (min_free_gb)."""

from __future__ import annotations

from pathlib import Path
import pytest

from somoman.config import Config
from somoman.downloader import DownloadManager, InsufficientSpaceError


def test_min_free_gb_guard_blocks_oversized_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Config()
    cfg.server.data_dir = tmp_path / "data"
    cfg.storage.models_dir = tmp_path / "models"
    cfg.storage.models_dir.mkdir(parents=True)
    cfg.storage.min_free_gb = 1.0

    dm = DownloadManager(cfg)

    # Simulate drive with 2.0 GiB free
    monkeypatch.setattr(
        "somoman.downloader.get_disk_usage",
        lambda _p: {
            "path": str(cfg.storage.models_dir),
            "free_bytes": 2 * (1024**3),
            "total_bytes": 100 * (1024**3),
            "used_bytes": 98 * (1024**3),
            "free_gb": 2.0,
            "total_gb": 100.0,
            "used_gb": 98.0,
        },
    )

    # 1.5 GiB download would leave 0.5 GiB < 1.0 GiB min_free_gb -> MUST FAIL
    with pytest.raises(InsufficientSpaceError):
        dm.start_download(
            repo_id="owner/big-model",
            files=["big.gguf"],
            _file_meta_override=[{"filename": "big.gguf", "size_bytes": int(1.5 * (1024**3))}],
        )

    # Raising min_free_gb to 1.8 GiB blocks even a 0.5 GiB download
    cfg.storage.min_free_gb = 1.8
    with pytest.raises(InsufficientSpaceError):
        dm.check_space(int(0.5 * (1024**3)))

    # Lowering needed size to 0.1 GiB passes (leaves 1.9 GiB >= 1.8 GiB)
    dm.check_space(int(0.1 * (1024**3)))
