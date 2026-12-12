"""llama-server command builder, process manager, and readiness probe."""

import json
import os
import socket
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

LogFn = Callable[[str], None]


def load_models_config(config_path: Optional[Path] = None) -> dict:
    """Load models.json configuration."""
    if config_path is None:
        config_path = Path(__file__).resolve().parent.parent / "configs" / "models.json"
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def merge_model_params(models_cfg: dict, model_name: Optional[str], overrides: Optional[dict] = None) -> dict:
    """Merge defaults, model-specific config, and runtime UI overrides."""
    merged = dict(models_cfg.get("defaults", {}))
    if isinstance(merged.get("chat_template_kwargs"), dict):
        merged["chat_template_kwargs"] = dict(merged["chat_template_kwargs"])

    def _apply(source: dict, skip_none: bool) -> None:
        for k, v in source.items():
            if skip_none and v is None:
                continue
            if k == "chat_template_kwargs" and isinstance(v, dict) and isinstance(merged.get(k), dict):
                merged[k] = {**merged[k], **v}
            else:
                merged[k] = v

    if model_name and model_name in models_cfg.get("models", {}):
        _apply(models_cfg["models"][model_name], skip_none=True)
    if overrides:
        _apply(overrides, skip_none=False)
    return merged


def build_server_command(
    server_bin: Path,
    model_path: Path,
    mmproj_path: Optional[Path],
    params: dict,
    host: str = "127.0.0.1",
    port: int = 8188,
) -> List[str]:
    """Build llama-server CLI argument list from merged model parameters."""
    cmd = [
        str(server_bin),
        "-m", str(model_path),
        "--host", host,
        "--port", str(port),
    ]

    flag_map = [
        ("ngl", "-ngl"),
        ("ctx_size", "-c"),
        ("flash_attn", "-fa"),
        ("parallel", "-np"),
        ("cache_type_k", "-ctk"),
        ("cache_type_v", "-ctv"),
        ("n_cpu_moe", "--n-cpu-moe"),
        ("temp", "--temp"),
        ("top_p", "--top-p"),
        ("top_k", "--top-k"),
        ("min_p", "--min-p"),
        ("presence_penalty", "--presence-penalty"),
        ("repeat_penalty", "--repeat-penalty"),
        ("reasoning", "--reasoning"),
        ("reasoning_budget", "--reasoning-budget"),
        ("reasoning_budget_message", "--reasoning-budget-message"),
    ]
    for key, flag in flag_map:
        val = params.get(key)
        if val is not None and str(val).strip() != "":
            cmd.extend([flag, str(val)])

    kwargs = params.get("chat_template_kwargs")
    reasoning_mode = str(params.get("reasoning") or "").strip().lower()
    if isinstance(kwargs, dict):
        kwargs = dict(kwargs)
        # Prevent Qwen4 Jinja template conflict when --reasoning off/on overrides reasoning_effort
        if reasoning_mode in ("off", "false", "0") and kwargs.get("reasoning_effort") not in (None, "off"):
            kwargs.pop("reasoning_effort", None)
        elif reasoning_mode in ("on", "true", "1") and kwargs.get("reasoning_effort") == "off":
            kwargs.pop("reasoning_effort", None)
    if kwargs:
        kwargs_str = kwargs if isinstance(kwargs, str) else json.dumps(kwargs, ensure_ascii=False)
        cmd.extend(["--chat-template-kwargs", kwargs_str])

    extra_args = params.get("extra_args") or []
    cmd.extend(str(a) for a in extra_args)

    if mmproj_path:
        cmd.extend(["--mmproj", str(mmproj_path)])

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
