"""Tests for named profiles and per-model defaults."""

from __future__ import annotations

from pathlib import Path
import pytest

from somoman.profiles import ProfileStore


def test_profile_lifecycle_and_defaults(tmp_path: Path) -> None:
    store = ProfileStore(tmp_path / "profiles.json")
    p1 = store.upsert(
        model_id="llama:qwen/qwen.gguf",
        name="Fast 16 Slots",
        params={"parallel": 16, "ctx_size": 131072, "device": "gpu:0"},
        set_default=True,
    )
    assert p1["id"] == "fast-16-slots"
    assert p1["is_default"] is True

    d = store.get_default_for_model("llama:qwen/qwen.gguf")
    assert d is not None and d["id"] == "fast-16-slots"

    p2 = store.upsert(
        model_id="llama:qwen/qwen.gguf",
        name="CPU Quiet",
        params={"parallel": 2, "device": "cpu"},
        set_default=False,
    )
    assert p2["is_default"] is False

    # Switch default
    store.set_default("llama:qwen/qwen.gguf", "cpu-quiet")
    assert store.get_default_for_model("llama:qwen/qwen.gguf")["id"] == "cpu-quiet"

    # Cross-model default must fail
    with pytest.raises(ValueError):
        store.set_default("llama:other/model.gguf", "cpu-quiet")

    # Deleting default clears mapping
    assert store.delete("cpu-quiet") is True
    assert store.get_default_for_model("llama:qwen/qwen.gguf") is None

    # Startup profile lifecycle
    store.set_startup_profile("fast-16-slots")
    assert store.get_startup_profile()["id"] == "fast-16-slots"
    assert store.list_all()["startup_profile"] == "fast-16-slots"
    store.delete("fast-16-slots")
    assert store.get_startup_profile() is None
