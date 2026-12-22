"""llama-server command builder, process manager, and readiness probe."""

import json
import os
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, List, Optional

from .models import (
    PARAM_SPECS,
    load_models_config,
    merge_model_params,
    normalize_chat_template_kwargs,
)

LogFn = Callable[[str], None]

__all__ = [
    "load_models_config",
    "merge_model_params",
    "build_server_command",
    "cleanup_processes",
    "start_llama_server",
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
    model_path: Path,
    mmproj_path: Optional[Path],
    params: dict,
    host: str = "127.0.0.1",
    port: int = 8188,
    draft_path: Optional[Path] = None,
) -> List[str]:
    """Build llama-server CLI argument list from merged model parameters."""
    cmd = [
        str(server_bin),
        "-m", str(model_path),
        "--host", host,
        "--port", str(port),
    ]

    for spec in PARAM_SPECS:
        val = params.get(spec.key)
        if val is not None and str(val).strip() != "":
            cmd.extend([spec.flag, str(val)])

    kwargs = normalize_chat_template_kwargs(params)
    if kwargs:
        kwargs_str = kwargs if isinstance(kwargs, str) else json.dumps(kwargs, ensure_ascii=False)
        cmd.extend(["--chat-template-kwargs", kwargs_str])

    extra_args = params.get("extra_args") or []
    cmd.extend(str(a) for a in extra_args)

    _append_args_dict(cmd, params.get("args"))

    if mmproj_path:
        cmd.extend(["--mmproj", str(mmproj_path)])

    if draft_path:
        cmd.extend(["-md", str(draft_path)])

    return cmd


def cleanup_processes() -> None:
    """Terminate any lingering llama-server, cloudflared, or tailscaled processes."""
    os.system("pkill -9 -f llama-server >/dev/null 2>&1")
    os.system("pkill -9 -f cloudflared >/dev/null 2>&1")
    os.system("pkill -9 -f tailscaled >/dev/null 2>&1")
    time.sleep(1)


def start_llama_server(
    cmd: List[str],
    ld_library_path: str,
    host: str = "127.0.0.1",
    port: int = 8188,
    timeout: int = 180,
    log_path: Path = Path("llama_server.log"),
    log: LogFn = print,
) -> subprocess.Popen:
    """Start llama-server in the background and stream logs until it accepts connections."""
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

    log(f"[server] 正在加载模型并监听 {host}:{port}（超时 {timeout}s）...")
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
                    log(f"[llama] {text}")

        if proc.poll() is not None:
            break

        if log_path.exists():
            content = log_path.read_text(encoding="utf-8", errors="ignore")
            if "listening on" in content or "HTTP server listening" in content:
                try:
                    with socket.create_connection((host, port), timeout=1):
                        ready = True
                        break
                except (ConnectionRefusedError, socket.timeout):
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
        raise RuntimeError(f"llama-server 未能正常启动。日志尾部:\n{tail}")

    log(f"[server] ✔ llama-server 已就绪，监听 {host}:{port}")
    return proc
