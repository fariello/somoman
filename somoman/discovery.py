"""Model discovery and GGUF architecture metadata inspection."""

from __future__ import annotations

import os
import re
import struct
from pathlib import Path
from typing import Any

from .config import Config


def dir_size_bytes(path: Path) -> int:
    total = 0
    try:
        for entry in os.scandir(path):
            if entry.is_file(follow_symlinks=False):
                total += entry.stat(follow_symlinks=False).st_size
            elif entry.is_dir(follow_symlinks=False) and not entry.name.startswith("."):
                total += dir_size_bytes(Path(entry.path))
    except OSError:
        pass
    return total


def read_gguf_memory_meta(path: Path) -> dict[str, Any]:
    """Read key architecture fields from a GGUF header to compute KV/SSM memory."""
    meta: dict[str, Any] = {}
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return meta
            _, _, n_kv = struct.unpack("<IQQ", f.read(20))

            def rstr() -> str:
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8", "replace")

            def rval(t: int) -> Any:
                if t == 0: return struct.unpack("<B", f.read(1))[0]
                if t == 1: return struct.unpack("<b", f.read(1))[0]
                if t == 2: return struct.unpack("<H", f.read(2))[0]
                if t == 3: return struct.unpack("<h", f.read(2))[0]
                if t == 4: return struct.unpack("<I", f.read(4))[0]
                if t == 5: return struct.unpack("<i", f.read(4))[0]
                if t == 6: return struct.unpack("<f", f.read(4))[0]
                if t == 7: return bool(struct.unpack("<B", f.read(1))[0])
                if t == 8: return rstr()
                if t == 9:
                    at, al = struct.unpack("<IQ", f.read(12))
                    sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}.get(at)
                    if sz is not None:
                        f.seek(sz * al, 1)
                        return None
                    for _ in range(al):
                        rval(at)
                    return None
                if t == 10: return struct.unpack("<Q", f.read(8))[0]
                if t == 11: return struct.unpack("<q", f.read(8))[0]
                if t == 12: return struct.unpack("<d", f.read(8))[0]
                raise ValueError(t)

            kv: dict[str, Any] = {}
            for _ in range(n_kv):
                k = rstr()
                vt = struct.unpack("<I", f.read(4))[0]
                v = rval(vt)
                if not k.startswith("tokenizer.") and v is not None:
                    kv[k] = v

        arch = str(kv.get("general.architecture") or "")
        blocks = int(kv.get(f"{arch}.block_count") or 0)
        max_ctx = int(kv.get(f"{arch}.context_length") or 32768)
        kv_heads = int(kv.get(f"{arch}.attention.head_count_kv") or kv.get(f"{arch}.attention.head_count") or 0)
        emb = int(kv.get(f"{arch}.embedding_length") or 0)
        q_heads = int(kv.get(f"{arch}.attention.head_count") or 1)
        k_len = int(kv.get(f"{arch}.attention.key_length") or (emb // max(1, q_heads)))
        v_len = int(kv.get(f"{arch}.attention.value_length") or k_len)
        full_interval = int(kv.get(f"{arch}.full_attention_interval") or 1)
        attn_layers = blocks // full_interval if full_interval > 1 else blocks
        ssm_layers = max(0, blocks - attn_layers)

        if arch == "deepseek2" and kv.get(f"{arch}.attention.kv_lora_rank"):
            kv_kib_f16 = (blocks * k_len * 2) / 1024.0
        else:
            kv_kib_f16 = (attn_layers * kv_heads * (k_len + v_len) * 2) / 1024.0

        ssm_mib_per_slot = 0.0
        if ssm_layers > 0:
            inner = int(kv.get(f"{arch}.ssm.inner_size") or 4096)
            state_sz = int(kv.get(f"{arch}.ssm.state_size") or 128)
            ssm_mib_per_slot = round((ssm_layers * inner * state_sz * 4) / (1024**2) + ssm_layers * 0.05, 1)

        meta = {
            "arch": arch,
            "max_ctx": max_ctx,
            "kv_kib_f16": round(kv_kib_f16, 2),
            "ssm_mib_per_slot": ssm_mib_per_slot,
            "attn_layers": attn_layers,
            "ssm_layers": ssm_layers,
        }
    except Exception:
        pass
    return meta


def default_llama_params(name: str, mmproj_path: str | None, default_port: int) -> dict[str, Any]:
    low = name.lower()
    alias = re.sub(r"[^a-zA-Z0-9._-]+", "-", name).strip("-").lower()
    base: dict[str, Any] = {
        "host": "0.0.0.0",
        "port": default_port,
        "alias": alias,
        "device": "gpu:0",
        "parallel": 4,
        "ctx_size": 32768,
        "kv_unified": True,
        "kv_unified_per_slot": 0,
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
        "flash_attn": "on",
        "fit": "on",
        "jinja": True,
        "reasoning": "auto",
        "use_mmproj": False,
        "temp": 0.7,
        "top_p": 0.9,
        "min_p": 0.01,
        "repeat_penalty": 1.0,
        "extra_args": "",
    }
    if "glm-4.7" in low:
        base.update({
            "alias": "glm-4.7-flash-abliterated",
            "parallel": 4,
            "ctx_size": 32768,
            "temp": 1.0,
            "top_p": 0.95,
            "min_p": 0.01,
            "repeat_penalty": 1.0,
        })
    elif "qwen3.5-9b" in low:
        base.update({
            "alias": "qwen3.5-9b-uncensored",
            "parallel": 8,
            "ctx_size": 65536,
            "temp": 0.7,
            "top_p": 0.8,
            "min_p": 0.0,
        })
    elif "qwen3.5-4b" in low:
        base.update({
            "alias": "qwen3.5-4b-uncensored",
            "parallel": 16,
            "ctx_size": 131072,
            "temp": 0.7,
            "top_p": 0.8,
            "min_p": 0.0,
        })
    if not mmproj_path:
        base["use_mmproj"] = False
    return base


def discover_models(cfg: Config) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    models_dir = cfg.storage.models_dir
    if not models_dir.is_dir():
        return models

    colibri_c = cfg.runners.colibri.c_dir
    llama_ok = cfg.runners.llama_cpp.binary.is_file()
    llama_port = cfg.runners.llama_cpp.default_port
    colibri_port = cfg.runners.colibri.default_port

    for entry in sorted(models_dir.iterdir(), key=lambda p: p.name.lower()):
        if entry.name.startswith("."):
            continue

        # Top-level single GGUF file directly in models_dir
        if entry.is_file() and entry.suffix.lower() == ".gguf" and not entry.name.lower().startswith(("mmproj-", "mtp-")):
            sz = entry.stat().st_size
            models.append({
                "id": f"llama:{entry.name}",
                "name": entry.stem,
                "filename": entry.name,
                "runner": "llama.cpp",
                "family": "gguf",
                "path": str(entry),
                "mmproj_path": None,
                "mmproj_gb": 0.0,
                "size_gb": round(sz / (1024**3), 2),
                "has_vision": False,
                "engine_available": llama_ok,
                "arch_meta": read_gguf_memory_meta(entry),
                "notes": "GGUF model run by llama.cpp (supports GPU, multi-GPU, or CPU placement).",
                "defaults": default_llama_params(entry.stem, None, llama_port),
            })
            continue

        if not entry.is_dir():
            continue

        # 1) Colibri qwen38 GGUF directory
        if (entry / "gguf.json").is_file():
            sz = dir_size_bytes(entry)
            models.append({
                "id": f"colibri:{entry.name}",
                "name": entry.name,
                "runner": "colibri",
                "family": "qwen38",
                "path": str(entry),
                "size_gb": round(sz / (1024**3), 2),
                "has_vision": False,
                "engine_available": (colibri_c / "qwen38").is_file(),
                "notes": "Colibri qwen38 engine (hybrid graphics card + disk streaming).",
                "defaults": {
                    "host": "0.0.0.0",
                    "port": colibri_port,
                    "device": "gpu:0",
                    "backend": "vulkan",
                    "ctx": 0,
                    "auto_tier": True,
                    "no_think": False,
                    "extra_args": "",
                },
            })
            continue

        # 2) Colibri glm53 container
        if (entry / ".converted.json").is_file():
            sz = dir_size_bytes(entry)
            models.append({
                "id": f"colibri:{entry.name}",
                "name": entry.name,
                "runner": "colibri",
                "family": "glm53",
                "path": str(entry),
                "size_gb": round(sz / (1024**3), 2),
                "has_vision": True,
                "engine_available": (colibri_c / "glm53").is_file(),
                "notes": "Colibri glm53 container. Defaults to CPU mode because glm53 Vulkan dense chain is experimental on RTX 50-series.",
                "defaults": {
                    "host": "0.0.0.0",
                    "port": colibri_port,
                    "device": "cpu",
                    "backend": "cpu",
                    "ctx": 0,
                    "auto_tier": False,
                    "no_think": True,
                    "extra_args": "",
                },
            })
            continue

        # 3) Colibri qwen36 safetensors container
        if (entry / "config.hf.json").is_file() and (entry / "model-00000.safetensors").is_file():
            sz = dir_size_bytes(entry)
            models.append({
                "id": f"colibri:{entry.name}",
                "name": entry.name,
                "runner": "colibri",
                "family": "qwen36",
                "path": str(entry),
                "size_gb": round(sz / (1024**3), 2),
                "has_vision": False,
                "engine_available": (colibri_c / "qwen36").is_file(),
                "notes": "Colibri qwen36 container (fast hybrid graphics card + system memory).",
                "defaults": {
                    "host": "0.0.0.0",
                    "port": colibri_port,
                    "device": "gpu:0",
                    "backend": "vulkan",
                    "ctx": 0,
                    "auto_tier": True,
                    "no_think": False,
                    "extra_args": "",
                },
            })
            continue

        # 4) llama.cpp GGUF model(s) inside directory (including split -00001-of-NNNNN)
        ggufs = sorted(
            p for p in entry.glob("*.gguf")
            if not p.name.lower().startswith(("mmproj-", "mtp-"))
            and not re.search(r"-000(?:0[2-9]|[1-9]\d)-of-\d+\.gguf$", p.name)
        )
        if ggufs:
            mmprojs = sorted(entry.glob("mmproj-*.gguf"))
            mmproj_path = str(mmprojs[0]) if mmprojs else None
            mmproj_gb = round(mmprojs[0].stat().st_size / (1024**3), 2) if mmprojs else 0.0
            for gf in ggufs:
                # If split GGUF, sum all shards of the same stem prefix
                split_m = re.match(r"^(.*)-00001-of-\d+\.gguf$", gf.name)
                if split_m:
                    sz = sum(s.stat().st_size for s in entry.glob(f"{split_m.group(1)}-*-of-*.gguf"))
                else:
                    sz = gf.stat().st_size
                label = gf.stem if len(ggufs) > 1 else entry.name
                models.append({
                    "id": f"llama:{entry.name}/{gf.name}",
                    "name": label,
                    "filename": gf.name,
                    "runner": "llama.cpp",
                    "family": "gguf",
                    "path": str(gf),
                    "mmproj_path": mmproj_path,
                    "mmproj_gb": mmproj_gb,
                    "size_gb": round(sz / (1024**3), 2),
                    "has_vision": mmproj_path is not None,
                    "engine_available": llama_ok,
                    "arch_meta": read_gguf_memory_meta(gf),
                    "notes": "GGUF model run by llama.cpp (supports GPU, multi-GPU, or CPU placement and parallel slots).",
                    "defaults": default_llama_params(entry.name, mmproj_path, llama_port),
                })

    return models
