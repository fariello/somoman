"""Hardware telemetry for multi-GPU, CPU, RAM, storage, and host IPs."""

from __future__ import annotations

import ipaddress
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any


def get_gpus_with_status() -> tuple[list[dict[str, Any]], str | None]:
    """Query all NVIDIA GPUs via nvidia-smi; also return any driver warning."""
    gpus: list[dict[str, Any]] = []
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,uuid,temperature.gpu,power.draw,power.limit,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if proc.returncode != 0:
            msg = (proc.stderr or proc.stdout or "").strip().splitlines()
            return gpus, (msg[0] if msg else f"nvidia-smi exited with code {proc.returncode}")
        out = proc.stdout.strip()
        if not out:
            return gpus, None

        def to_num(val: str) -> float | None:
            try:
                return float(val)
            except ValueError:
                return None

        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 9:
                continue
            idx = int(parts[0]) if parts[0].isdigit() else len(gpus)
            vram_used = to_num(parts[6])
            vram_total = to_num(parts[7])
            gpus.append({
                "index": idx,
                "id": f"gpu:{idx}",
                "vendor": "nvidia",
                "name": parts[1],
                "uuid": parts[2],
                "temp_c": to_num(parts[3]),
                "power_w": to_num(parts[4]),
                "power_limit_w": to_num(parts[5]),
                "vram_used_mib": vram_used,
                "vram_total_mib": vram_total,
                "vram_free_mib": round(vram_total - vram_used, 1) if (vram_total is not None and vram_used is not None) else None,
                "util_pct": to_num(parts[8]),
            })
        return gpus, None
    except FileNotFoundError:
        return gpus, None
    except Exception as exc:
        return gpus, str(exc)


def get_gpus() -> list[dict[str, Any]]:
    gpus, _ = get_gpus_with_status()
    return gpus


def get_cpu_info() -> dict[str, Any]:
    model = "CPU"
    logical = os.cpu_count() or 1
    physical = logical
    try:
        cores: set[tuple[str, str]] = set()
        phys_id = "0"
        core_id = "0"
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name") and model == "CPU":
                model = line.split(":", 1)[1].strip()
            elif line.startswith("physical id"):
                phys_id = line.split(":", 1)[1].strip()
            elif line.startswith("core id"):
                core_id = line.split(":", 1)[1].strip()
                cores.add((phys_id, core_id))
        if cores:
            physical = len(cores)
    except Exception:
        pass
    return {
        "name": model,
        "physical_cores": physical,
        "logical_cores": logical,
    }


def get_host_ipv4s() -> list[str]:
    ips: list[str] = []
    try:
        out = subprocess.check_output(["ip", "-4", "-brief", "addr"], text=True, timeout=2)
        for line in out.splitlines():
            for tok in line.split()[2:]:
                ip = tok.split("/")[0]
                try:
                    addr = ipaddress.IPv4Address(ip)
                except ValueError:
                    continue
                if not addr.is_loopback and ip not in ips:
                    ips.append(ip)
    except Exception:
        pass
    return ips


def get_disk_usage(models_dir: Path) -> dict[str, Any]:
    target = models_dir if models_dir.exists() else models_dir.parent
    while not target.exists() and target != target.parent:
        target = target.parent
    du = shutil.disk_usage(target)
    return {
        "path": str(models_dir),
        "free_bytes": du.free,
        "total_bytes": du.total,
        "used_bytes": du.used,
        "free_gb": round(du.free / (1024**3), 2),
        "total_gb": round(du.total / (1024**3), 2),
        "used_gb": round(du.used / (1024**3), 2),
    }


def get_hardware_snapshot(models_dir: Path, min_free_gb: float) -> dict[str, Any]:
    ram_total_gb = 0.0
    ram_avail_gb = 0.0
    try:
        meminfo: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            k, _, rest = line.partition(":")
            meminfo[k] = int(rest.strip().split()[0])
        ram_total_gb = round(meminfo.get("MemTotal", 0) / (1024**2), 2)
        ram_avail_gb = round(meminfo.get("MemAvailable", 0) / (1024**2), 2)
    except Exception:
        pass

    gpus, gpu_warning = get_gpus_with_status()
    disk = get_disk_usage(models_dir)
    disk["min_free_gb"] = min_free_gb

    return {
        "gpus": gpus,
        "gpu_warning": gpu_warning,
        "cpu": get_cpu_info(),
        "ram": {
            "total_gb": ram_total_gb,
            "used_gb": round(max(0.0, ram_total_gb - ram_avail_gb), 2),
            "avail_gb": ram_avail_gb,
        },
        "disk": disk,
        "host_ips": get_host_ipv4s(),
    }
