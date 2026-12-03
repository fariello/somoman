"""Multi-GPU / CPU model runner & instance lifecycle manager."""

from __future__ import annotations

import json
import os
import re
import secrets
import shlex
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .config import Config
from .discovery import discover_models
from .profiles import ProfileStore


def detect_external_servers() -> list[dict[str, Any]]:
    """Inspect OS process table for running llama-server or Colibri servers."""
    found: list[dict[str, Any]] = []
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,etimes,args"], text=True, timeout=3)
    except Exception:
        return found

    for line in out.splitlines()[1:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        pid_s, etimes_s, args = parts
        if "somoman" in args or "ps -eo" in args:
            continue
        try:
            pid = int(pid_s)
            uptime_s = int(etimes_s)
        except ValueError:
            continue

        if "llama-server" in args and not args.startswith(("bash ", "sh ")):
            port_m = re.search(r"--port\s+(\d+)", args)
            host_m = re.search(r"--host\s+(\S+)", args)
            model_m = re.search(r"(?:--model|-m)\s+(\S+)", args)
            alias_m = re.search(r"--alias\s+(\S+)", args)
            found.append({
                "runner": "llama.cpp",
                "pid": pid,
                "uptime_s": uptime_s,
                "port": int(port_m.group(1)) if port_m else 8080,
                "host": host_m.group(1) if host_m else "127.0.0.1",
                "model_path": model_m.group(1) if model_m else "",
                "alias": alias_m.group(1) if alias_m else "",
                "cmd": args,
            })
        elif re.search(r"/c/coli\s+(serve|web)\b", args):
            port_m = re.search(r"--port\s+(\d+)", args)
            host_m = re.search(r"--host\s+(\S+)", args)
            model_m = re.search(r"--model\s+(\S+)", args)
            found.append({
                "runner": "colibri",
                "pid": pid,
                "uptime_s": uptime_s,
                "port": int(port_m.group(1)) if port_m else 8000,
                "host": host_m.group(1) if host_m else "127.0.0.1",
                "model_path": model_m.group(1) if model_m else "",
                "alias": Path(model_m.group(1)).name if model_m else "colibri",
                "cmd": args,
            })
    return found


def probe_http_health(runner: str, port: int) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/health"
    try:
        with urllib.request.urlopen(url, timeout=1.5) as resp:
            raw = resp.read().decode("utf-8", "replace")
            try:
                data = json.loads(raw)
            except ValueError:
                data = {"raw": raw}
            status_val = data.get("status", "ok") if isinstance(data, dict) else "ok"
            state = "ready" if status_val in ("ok", "ready", True) else str(status_val)
            info: dict[str, Any] = {"state": state}
            if runner == "llama.cpp" and state == "ready":
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/slots", timeout=1.5) as sr:
                        slots = json.loads(sr.read().decode("utf-8", "replace"))
                        if isinstance(slots, list):
                            info["slots_total"] = len(slots)
                            info["slots_busy"] = sum(1 for s in slots if s.get("is_processing"))
                            if slots:
                                info["n_ctx"] = slots[0].get("n_ctx")
                except Exception:
                    pass
            return info
    except urllib.error.HTTPError as he:
        return {"state": "loading" if he.code == 503 else f"http_{he.code}"}
    except Exception:
        return {"state": "loading"}


def _parse_device_spec(device: str) -> tuple[str, list[int]]:
    """Parse device selector: 'cpu', 'all', 'gpu:0', 'gpu:0,1', or '0,1'."""
    raw = (device or "gpu:0").strip().lower()
    if raw == "cpu":
        return "cpu", []
    if raw == "all":
        return "all", []
    cleaned = raw.removeprefix("gpu:")
    indices: list[int] = []
    for part in cleaned.split(","):
        part = part.strip()
        if not part:
            continue
        if not part.isdigit():
            raise ValueError(f"Invalid device selector: '{device}'. Use 'cpu', 'all', 'gpu:0', or 'gpu:0,1'.")
        idx = int(part)
        if idx not in indices:
            indices.append(idx)
    if not indices:
        return "gpu", [0]
    return "gpu", indices


class InstanceManager:
    """Manages one or more model server instances across GPUs and CPUs."""

    def __init__(self, cfg: Config, profiles: ProfileStore) -> None:
        self.cfg = cfg
        self.profiles = profiles
        self.lock = threading.Lock()
        self._instances: dict[str, dict[str, Any]] = {}  # instance_id -> record (with _proc, _log_fp)

    def build_command(self, model: dict[str, Any], params: dict[str, Any]) -> tuple[list[str], dict[str, str], str]:
        runner = model["runner"]
        env = os.environ.copy()
        extra_str = str(params.get("extra_args") or "").strip()
        extra = shlex.split(extra_str) if extra_str else []

        host = str(params.get("host") or "0.0.0.0").strip()
        if not re.match(r"^[0-9a-zA-Z.:_-]+$", host):
            raise ValueError("Invalid bind host")
        default_port = self.cfg.runners.llama_cpp.default_port if runner == "llama.cpp" else self.cfg.runners.colibri.default_port
        port = int(params.get("port") or default_port)
        if not (1024 <= port <= 65535):
            raise ValueError("Port must be between 1024 and 65535")

        dev_mode, gpu_indices = _parse_device_spec(str(params.get("device") or model.get("defaults", {}).get("device") or "gpu:0"))

        if runner == "llama.cpp":
            binary = self.cfg.runners.llama_cpp.binary
            if not binary.is_file():
                raise ValueError(f"llama-server not found at {binary}")
            lib_dir = self.cfg.runners.llama_cpp.lib_dir
            env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")

            argv = [str(binary), "--model", model["path"], "--host", host, "--port", str(port)]
            if dev_mode == "cpu":
                env["CUDA_VISIBLE_DEVICES"] = ""
                argv += ["--n-gpu-layers", "0"]
            elif dev_mode == "gpu" and gpu_indices:
                env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_indices)
            # dev_mode == "all": leave CUDA_VISIBLE_DEVICES untouched so llama.cpp spans all GPUs

            alias = str(params.get("alias") or "").strip()
            if alias:
                argv += ["--alias", alias]
            parallel = int(params.get("parallel") or 0)
            if parallel > 0:
                argv += ["--parallel", str(parallel)]
            ctx_size = int(params.get("ctx_size") or 0)
            if ctx_size > 0:
                argv += ["--ctx-size", str(ctx_size)]
            if params.get("kv_unified"):
                argv.append("--kv-unified")
                per_slot = int(params.get("kv_unified_per_slot") or 0)
                if per_slot > 0:
                    argv += ["--kv-unified-per-slot", str(per_slot)]
            ctk = str(params.get("cache_type_k") or "").strip()
            ctv = str(params.get("cache_type_v") or "").strip()
            if ctk:
                argv += ["--cache-type-k", ctk]
            if ctv:
                argv += ["--cache-type-v", ctv]
            fa = str(params.get("flash_attn") or "on").strip()
            if fa in ("on", "off", "auto"):
                argv += ["--flash-attn", fa]
            fit = str(params.get("fit") or "on").strip()
            if fit in ("on", "off") and dev_mode != "cpu":
                argv += ["--fit", fit]
            if params.get("jinja", True):
                argv.append("--jinja")
            reasoning = str(params.get("reasoning") or "auto").strip()
            if reasoning in ("on", "off", "auto"):
                argv += ["--reasoning", reasoning]
            if params.get("use_mmproj") and model.get("mmproj_path"):
                argv += ["--mmproj", model["mmproj_path"]]
            for flag, key in (("--temp", "temp"), ("--top-p", "top_p"), ("--min-p", "min_p"), ("--repeat-penalty", "repeat_penalty")):
                val = params.get(key)
                if val is not None and str(val) != "":
                    argv += [flag, str(float(val))]
            argv += extra
            return argv, env, str(lib_dir)

        if runner == "colibri":
            launcher = self.cfg.runners.colibri.launcher
            if not launcher.is_file():
                raise ValueError(f"Colibri launcher not found at {launcher}")
            backend = str(params.get("backend") or ("cpu" if dev_mode == "cpu" else "vulkan")).strip().lower()
            if dev_mode == "cpu":
                backend = "cpu"
            if backend == "vulkan":
                env["COLI_VULKAN"] = "1"
                env["COLI_VK_SHADERS"] = str(self.cfg.runners.colibri.c_dir / "shaders")
                if gpu_indices:
                    env["COLI_VK_DEV"] = str(gpu_indices[0])
                if model.get("family") == "glm53":
                    env["COLI_VK_CHAIN"] = "0"
            else:
                env.pop("COLI_VULKAN", None)
                env.pop("COLI_CUDA", None)

            argv = [
                self.cfg.runners.colibri.python,
                str(launcher),
                "serve",
                "--model", model["path"],
                "--host", host,
                "--port", str(port),
            ]
            ctx = int(params.get("ctx") or 0)
            if ctx > 0:
                argv += ["--ctx", str(ctx)]
            if params.get("auto_tier"):
                argv.append("--auto-tier")
            if params.get("no_think"):
                argv.append("--no-think")
            argv += extra
            return argv, env, str(self.cfg.runners.colibri.c_dir.parent)

        raise ValueError(f"Unsupported runner: {runner}")

    def resolve_launch(
        self,
        *,
        model_id: str | None = None,
        profile_id: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], str | None]:
        models = {m["id"]: m for m in discover_models(self.cfg)}
        used_profile: str | None = None
        merged: dict[str, Any] = {}

        if profile_id:
            prof = self.profiles.get(profile_id)
            if not prof:
                raise ValueError(f"Profile not found: {profile_id}")
            model_id = model_id or prof["model_id"]
            if model_id not in models:
                raise ValueError(f"Model '{model_id}' for profile '{profile_id}' is not installed")
            merged.update(models[model_id]["defaults"])
            merged.update(prof["params"])
            used_profile = prof["id"]
        else:
            if not model_id or model_id not in models:
                raise ValueError(f"Unknown model id: {model_id}")
            merged.update(models[model_id]["defaults"])
            default_prof = self.profiles.get_default_for_model(model_id)
            if default_prof:
                merged.update(default_prof["params"])
                used_profile = default_prof["id"]

        if params:
            merged.update(params)

        return models[model_id], merged, used_profile

    def _terminate_pid(self, pid: int, pgid: bool = False) -> None:
        try:
            if pgid:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
            else:
                os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except Exception:
            try:
                os.kill(pid, signal.SIGTERM)
            except Exception:
                pass

    def _stop_instance_locked(self, instance_id: str) -> bool:
        rec = self._instances.get(instance_id)
        if not rec:
            # Check if it's an external PID id ("ext:<pid>")
            if instance_id.startswith("ext:"):
                try:
                    pid = int(instance_id.split(":", 1)[1])
                except ValueError:
                    return False
                self._terminate_pid(pid, pgid=False)
                self._wait_pids_gone([pid])
                return True
            return False

        proc: subprocess.Popen[bytes] | None = rec.get("_proc")
        pid = rec["pid"]
        if proc is not None and proc.poll() is None:
            self._terminate_pid(pid, pgid=True)
            self._wait_pids_gone([pid], proc=proc)
        fp = rec.get("_log_fp")
        if fp is not None:
            try:
                fp.close()
            except Exception:
                pass
        del self._instances[instance_id]
        return True

    def _wait_pids_gone(self, pids: list[int], proc: subprocess.Popen[bytes] | None = None, timeout: float = 8.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if proc is not None and proc.poll() is not None:
                return
            alive = []
            for p in pids:
                try:
                    os.kill(p, 0)
                    alive.append(p)
                except ProcessLookupError:
                    pass
            if not alive:
                return
            time.sleep(0.2)
        for p in pids:
            try:
                os.killpg(os.getpgid(p), signal.SIGKILL)
            except Exception:
                try:
                    os.kill(p, signal.SIGKILL)
                except Exception:
                    pass

    def stop_instance(self, instance_id: str) -> bool:
        with self.lock:
            return self._stop_instance_locked(instance_id)

    def stop_all(self) -> dict[str, Any]:
        with self.lock:
            stopped: list[str] = []
            for iid in list(self._instances.keys()):
                if self._stop_instance_locked(iid):
                    stopped.append(iid)
            for ext in detect_external_servers():
                self._terminate_pid(ext["pid"], pgid=False)
                self._wait_pids_gone([ext["pid"]])
                stopped.append(f"ext:{ext['pid']}")
            time.sleep(0.3)
            return {"stopped": stopped}

    def start_instance(
        self,
        *,
        model_id: str | None = None,
        profile_id: str | None = None,
        params: dict[str, Any] | None = None,
        exclusive: bool = True,
    ) -> dict[str, Any]:
        model, merged, used_profile = self.resolve_launch(model_id=model_id, profile_id=profile_id, params=params)
        argv, env, cwd = self.build_command(model, merged)
        port = int(merged.get("port") or (self.cfg.runners.llama_cpp.default_port if model["runner"] == "llama.cpp" else self.cfg.runners.colibri.default_port))
        device = str(merged.get("device") or "gpu:0")

        with self.lock:
            if exclusive:
                for iid in list(self._instances.keys()):
                    self._stop_instance_locked(iid)
                for ext in detect_external_servers():
                    self._terminate_pid(ext["pid"], pgid=False)
                    self._wait_pids_gone([ext["pid"]])
                time.sleep(0.3)
            else:
                # Non-exclusive: still refuse colliding on an already-bound port
                for inst in self._list_locked():
                    if inst["port"] == port and inst["state"] not in ("exited", "stopped"):
                        raise ValueError(f"Port {port} is already in use by {inst['model_name']} ({inst['id']}). Choose another port or use exclusive mode.")

            iid = f"inst-{secrets.token_hex(4)}"
            log_path = self.cfg.server.data_dir / "logs" / f"{iid}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_fp = open(log_path, "wb")
            log_fp.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] LAUNCH: {shlex.join(argv)}\n".encode("utf-8"))
            log_fp.flush()

            proc = subprocess.Popen(
                argv,
                cwd=cwd,
                env=env,
                stdout=log_fp,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            rec = {
                "id": iid,
                "managed": True,
                "model_id": model["id"],
                "model_name": model["name"],
                "profile": used_profile,
                "runner": model["runner"],
                "device": device,
                "host": str(merged.get("host") or "0.0.0.0"),
                "port": port,
                "pid": proc.pid,
                "started_at": time.time(),
                "params": merged,
                "cmd": shlex.join(argv),
                "log_file": str(log_path),
                "_proc": proc,
                "_log_fp": log_fp,
            }
            self._instances[iid] = rec
            return self._public_view(rec)

    def _public_view(self, rec: dict[str, Any]) -> dict[str, Any]:
        proc: subprocess.Popen[bytes] | None = rec.get("_proc")
        out = {k: v for k, v in rec.items() if not k.startswith("_")}
        out["uptime_s"] = int(max(0, time.time() - rec.get("started_at", time.time())))
        if proc is not None and proc.poll() is not None:
            out["state"] = f"exited ({proc.returncode})"
        else:
            out.update(probe_http_health(rec["runner"], rec["port"]))
        return out

    def _list_locked(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        managed_pids: set[int] = set()
        for rec in self._instances.values():
            managed_pids.add(rec["pid"])
            result.append(self._public_view(rec))
        for ext in detect_external_servers():
            if ext["pid"] in managed_pids:
                continue
            health = probe_http_health(ext["runner"], ext["port"])
            log_file = ""
            if ext["runner"] == "llama.cpp" and ext.get("model_path"):
                cand = Path(ext["model_path"]).parent / "llama-server.log"
                if cand.is_file():
                    log_file = str(cand)
            result.append({
                "id": f"ext:{ext['pid']}",
                "managed": False,
                "model_id": None,
                "model_name": ext["alias"] or Path(ext["model_path"]).name,
                "profile": None,
                "runner": ext["runner"],
                "device": "external",
                "host": ext["host"],
                "port": ext["port"],
                "pid": ext["pid"],
                "uptime_s": ext["uptime_s"],
                "cmd": ext["cmd"],
                "log_file": log_file,
                **health,
            })
        return result

    def list_instances(self) -> list[dict[str, Any]]:
        with self.lock:
            return self._list_locked()

    def read_logs(self, instance_id: str | None = None, lines: int = 160) -> str:
        with self.lock:
            instances = self._list_locked()
        target: dict[str, Any] | None = None
        if instance_id:
            target = next((i for i in instances if i["id"] == instance_id), None)
        elif instances:
            target = instances[0]
        if not target or not target.get("log_file"):
            return "(no active server log)"
        p = Path(target["log_file"])
        if not p.is_file():
            return "(log file not created yet)"
        try:
            with open(p, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 65536))
                text = f.read().decode("utf-8", "replace")
            return "\n".join(text.splitlines()[-lines:])
        except Exception as exc:
            return f"(error reading log: {exc})"
