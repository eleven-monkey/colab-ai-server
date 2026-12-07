"""Cloudflare Tunnel downloader and lifecycle manager."""

import os
import re
import subprocess
import urllib.request
from pathlib import Path
from typing import Callable, Optional

from .secrets_helper import get_cloudflare_config

LogFn = Callable[[str], None]
CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
TRYCLOUDFLARE_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")


def ensure_cloudflared(bin_path: Path = Path("cloudflared"), log: LogFn = print) -> Path:
    """Download cloudflared binary if not present and return its absolute path."""
    resolved = bin_path.resolve()
    if not resolved.exists():
        log("[tunnel] 正在下载 cloudflared...")
        resolved.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(CLOUDFLARED_URL, resolved)
        os.chmod(resolved, 0o755)
        log("[tunnel] cloudflared 准备就绪。")
    return resolved


def start_tunnel(
    port: int = 8188,
    tunnel_token: Optional[str] = None,
    custom_domain: Optional[str] = None,
    bin_path: Path = Path("cloudflared"),
    log: LogFn = print,
) -> subprocess.Popen:
    """Start Cloudflare Tunnel using Colab Secret/provided token or quick temporary tunnel."""
    cf_bin = ensure_cloudflared(bin_path, log=log)
    secret_cfg = get_cloudflare_config()

    token = (tunnel_token if tunnel_token is not None else secret_cfg.get("tunnel_token", "")).strip()
    domain = (custom_domain if custom_domain is not None else secret_cfg.get("custom_domain", "")).strip()

    if token:
        log("[tunnel] 使用已配置的 Cloudflare Tunnel Token 启动专属隧道...")
        cmd = [str(cf_bin), "tunnel", "--no-autoupdate", "run", "--token", token]
        if domain:
            base = domain.rstrip("/")
            log("=" * 60)
            log(f"API 基础地址: {base}")
            log(f"OpenAI 兼容接口: {base}/v1")
            log("=" * 60)
    else:
        log("[tunnel] 未检测到 CF_TUNNEL_TOKEN，启动临时随机隧道 (trycloudflare.com)...")
        cmd = [str(cf_bin), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"]

    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )


def stream_tunnel_logs(tunnel_proc: subprocess.Popen, server_proc: subprocess.Popen) -> None:
    """Stream tunnel output until interrupted, then clean up both processes."""
    try:
        print("[tunnel] 服务运行中。如需停止，请中断单元格或点击停止按钮。\n")
        assert tunnel_proc.stdout is not None
        for line in iter(tunnel_proc.stdout.readline, ""):
            text = line.strip()
            if text:
                match = TRYCLOUDFLARE_RE.search(text)
                if match:
                    url = match.group(0)
                    print("\n" + "=" * 60)
                    print(f"临时公网地址: {url}")
                    print(f"OpenAI 兼容接口: {url}/v1")
                    print("=" * 60 + "\n")
                print(text)
    except KeyboardInterrupt:
        print("\n[tunnel] 检测到停止信号，正在关闭服务...")
    finally:
        tunnel_proc.terminate()
        server_proc.terminate()
        print("[tunnel] API 服务与隧道已关闭。")
