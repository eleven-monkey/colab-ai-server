"""sd-server command builder, process manager, and readiness probe."""

import os
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .models import PARAM_SPECS, load_models_config, merge_model_params

LogFn = Callable[[str], None]

__all__ = [
    "load_models_config",
    "merge_model_params",
    "build_server_command",
    "cleanup_processes",
    "start_sd_server",
]


def _append_args_dict(cmd: List[str], args_dict: Any) -> None:
    """Append structured {flag: value} CLI arguments to cmd."""
    if not isinstance(args_dict, dict):
        return
    for flag, val in args_dict.items():
        if val is None or val is False:
            continue
        if val is True:
            cmd.append(str(flag))
        elif isinstance(val, list):
            for item in val:
                if item is not None and str(item).strip() != "":
                    cmd.extend([str(flag), str(item)])
        elif str(val).strip() != "":
            cmd.extend([str(flag), str(val)])


def build_server_command(
    server_bin: Path,
    assets: Dict[str, Optional[Path]],
    params: dict,
    host: str = "127.0.0.1",
    port: int = 1234,
) -> List[str]:
    """Build sd-server CLI argument list from downloaded assets and merged parameters."""
    diffusion_path = assets.get("diffusion_model_path")
    if not diffusion_path:
        raise ValueError("缺少 diffusion_model_path。")

    cmd = [
        str(server_bin),
        "--diffusion-model", str(diffusion_path),
    ]
    if assets.get("llm_path"):
        cmd.extend(["--llm", str(assets["llm_path"])])
    if assets.get("llm_vision_path"):
        cmd.extend(["--llm_vision", str(assets["llm_vision_path"])])
    if assets.get("vae_path"):
        cmd.extend(["--vae", str(assets["vae_path"])])
    if assets.get("tokenizer_path"):
        cmd.extend(["--tokenizer", str(assets["tokenizer_path"])])

    for spec in PARAM_SPECS:
        val = params.get(spec.key)
        if val is not None and str(val).strip() != "":
            cmd.extend([spec.flag, str(val)])

    extra_args = params.get("extra_args") or []
    cmd.extend(str(a) for a in extra_args)

    _append_args_dict(cmd, params.get("args"))

    cmd.extend([
        "--listen-ip", host,
        "--listen-port", str(port),
    ])
    return cmd


def cleanup_processes() -> None:
    """Terminate any lingering sd-server, gateway, cloudflared, or tailscaled processes."""
    os.system("pkill -9 -f sd-server >/dev/null 2>&1")
    os.system("pkill -9 -f 'src\\.gateway' >/dev/null 2>&1")
    os.system("pkill -9 -f cloudflared >/dev/null 2>&1")
    os.system("pkill -9 -f tailscaled >/dev/null 2>&1")
    time.sleep(1)


def start_sd_server(
    cmd: List[str],
    ld_library_path: str,
    host: str = "127.0.0.1",
    port: int = 1234,
    timeout: int = 300,
    log_path: Path = Path("sd_server.log"),
    log: LogFn = print,
) -> subprocess.Popen:
    """Start sd-server in the background and wait until its TCP port accepts connections."""
    if log_path.exists():
        log_path.unlink()

    env = os.environ.copy()
    if ld_library_path:
        env["LD_LIBRARY_PATH"] = ld_library_path

    log("[server] 启动命令: " + " ".join(cmd))
    log_file = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=log_file,
        stderr=log_file,
        start_new_session=True,
    )

    log(f"[server] 正在启动 sd-server 并监听 {host}:{port}（超时 {timeout}s）...")
    ready = False
    read_offset = 0
    for _ in range(timeout):
        time.sleep(1)

        if log_path.exists():
            with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
                f.seek(read_offset)
                chunk = f.read()
                read_offset = f.tell()
            for line in chunk.splitlines():
                text = line.strip()
                if text:
                    log(f"[sd-server] {text}")

        if proc.poll() is not None:
            break

        try:
            with socket.create_connection((host, port), timeout=1):
                ready = True
                break
        except (ConnectionRefusedError, OSError):
            continue

    log_file.close()

    if not ready:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        tail = ""
        if log_path.exists():
            tail = log_path.read_text(encoding="utf-8", errors="ignore")[-3000:]
        raise RuntimeError(f"sd-server 未能正常启动。日志尾部:\n{tail}")

    log(f"[server] ✔ sd-server 已就绪，监听 {host}:{port}")
    return proc
