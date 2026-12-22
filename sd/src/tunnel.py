"""Tunnel managers for Cloudflare Tunnel (HTTP/2) and Tailscale (userspace networking)."""

import os
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Callable, Optional

from .secrets_helper import get_cloudflare_config, get_tailscale_authkey

LogFn = Callable[[str], None]
CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
TRYCLOUDFLARE_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
TAILSCALE_SOCKET = "/var/run/tailscale/tailscaled.sock"
TAILSCALE_STATE_DIR = "/content/runtime/tailscale"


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
    """Start Cloudflare Tunnel using HTTP/2 for better stability in Colab/Kaggle."""
    cf_bin = ensure_cloudflared(bin_path, log=log)
    secret_cfg = get_cloudflare_config()

    token = (tunnel_token if tunnel_token is not None else secret_cfg.get("tunnel_token", "")).strip()
    domain = (custom_domain if custom_domain is not None else secret_cfg.get("custom_domain", "")).strip()

    if token:
        log("[tunnel] 使用已配置的 Cloudflare Tunnel Token 启动专属隧道 (HTTP/2)...")
        cmd = [str(cf_bin), "tunnel", "--no-autoupdate", "--protocol", "http2", "run", "--token", token]
        if domain:
            base = domain.rstrip("/")
            log("=" * 60)
            log(f"API 基础地址: {base}")
            log(f"异步任务提交 (POST): {base}/tasks")
            log(f"异步任务查询 (GET) : {base}/tasks/{{task_id}}")
            log(f"OpenAI 兼容 (心跳): {base}/v1/images/generations")
            log("=" * 60)
    else:
        log("[tunnel] 未检测到 CF_TUNNEL_TOKEN，启动临时随机隧道 (trycloudflare.com, HTTP/2)...")
        cmd = [
            str(cf_bin),
            "tunnel",
            "--no-autoupdate",
            "--protocol",
            "http2",
            "--url",
            f"http://127.0.0.1:{port}",
        ]

    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )


def _terminate_all(procs: list) -> None:
    for p in procs:
        if p is not None:
            try:
                p.terminate()
            except Exception:
                pass


def stream_tunnel_logs(
    tunnel_proc: subprocess.Popen,
    server_proc: subprocess.Popen,
    gateway_proc: Optional[subprocess.Popen] = None,
) -> None:
    """Stream tunnel output until interrupted, then clean up all processes."""
    try:
        print("[tunnel] 服务运行中。如需停止，请中断单元格或按 Ctrl+C。\n", flush=True)
        assert tunnel_proc.stdout is not None
        for line in iter(tunnel_proc.stdout.readline, ""):
            if server_proc.poll() is not None:
                print(f"\n[server] ⚠️ sd-server 已退出 (code={server_proc.returncode})，请检查 sd_server.log。", flush=True)
                break
            if gateway_proc is not None and gateway_proc.poll() is not None:
                print(f"\n[gateway] ⚠️ 心跳中继网关已退出 (code={gateway_proc.returncode})，请检查 gateway.log。", flush=True)
                break
            text = line.strip()
            if text:
                match = TRYCLOUDFLARE_RE.search(text)
                if match:
                    url = match.group(0)
                    print("\n" + "=" * 60, flush=True)
                    print(f"临时公网地址: {url}", flush=True)
                    print(f"异步任务提交 (POST): {url}/tasks", flush=True)
                    print(f"异步任务查询 (GET) : {url}/tasks/{{task_id}}", flush=True)
                    print(f"OpenAI 兼容 (心跳): {url}/v1/images/generations", flush=True)
                    print("=" * 60 + "\n", flush=True)
                print(text, flush=True)
    except KeyboardInterrupt:
        print("\n[tunnel] 检测到停止信号，正在关闭服务...", flush=True)
    finally:
        _terminate_all([tunnel_proc, gateway_proc, server_proc])
        print("[tunnel] API 服务、心跳网关与隧道已关闭。", flush=True)


def ensure_tailscale(log: LogFn = print) -> None:
    """Install Tailscale CLI/daemon if not already installed."""
    if shutil.which("tailscaled") and shutil.which("tailscale"):
        return
    log("[tailscale] 正在安装 Tailscale...")
    res = subprocess.run(
        ["bash", "-c", "curl -fsSL https://tailscale.com/install.sh | sh"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Tailscale 安装失败:\n{res.stdout[-1500:]}")
    log("[tailscale] ✔ Tailscale 安装完成。")


def start_tailscale_tunnel(
    port: int = 8188,
    authkey: Optional[str] = None,
    hostname: str = "colab-sd",
    state_dir: Optional[Path] = None,
    log: LogFn = print,
) -> subprocess.Popen:
    """Start tailscaled in userspace-networking mode and authenticate with TS_AUTHKEY."""
    key = (authkey if authkey is not None else (get_tailscale_authkey() or "")).strip()
    if not key:
        raise ValueError("未检测到 TS_AUTHKEY，请在 Colab Secrets / 环境变量中配置 TS_AUTHKEY 或通过 --ts-authkey 传入。")

    ensure_tailscale(log=log)
    resolved_state_dir = state_dir or Path(TAILSCALE_STATE_DIR if Path("/content").exists() else "/tmp/tailscale_state")
    Path(TAILSCALE_SOCKET).parent.mkdir(parents=True, exist_ok=True)
    resolved_state_dir.mkdir(parents=True, exist_ok=True)

    if Path(TAILSCALE_SOCKET).exists():
        Path(TAILSCALE_SOCKET).unlink()

    daemon_cmd = [
        "tailscaled",
        "--tun=userspace-networking",
        f"--statedir={resolved_state_dir}",
        f"--socket={TAILSCALE_SOCKET}",
    ]
    log("[tailscale] 启动 userspace-networking 守护进程...")
    daemon_proc = subprocess.Popen(
        daemon_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )

    for _ in range(20):
        if Path(TAILSCALE_SOCKET).exists():
            break
        if daemon_proc.poll() is not None:
            out = daemon_proc.stdout.read() if daemon_proc.stdout else ""
            raise RuntimeError(f"tailscaled 启动失败:\n{out}")
        time.sleep(0.5)

    up_cmd = [
        "tailscale",
        f"--socket={TAILSCALE_SOCKET}",
        "up",
        f"--authkey={key}",
        f"--hostname={hostname}",
        "--accept-dns=false",
    ]
    log(f"[tailscale] 正在接入 Tailnet（主机名: {hostname}）...")
    up_res = subprocess.run(up_cmd, capture_output=True, text=True)
    if up_res.returncode != 0:
        daemon_proc.terminate()
        raise RuntimeError(f"tailscale up 失败:\n{up_res.stdout}\n{up_res.stderr}")

    ip_res = subprocess.run(
        ["tailscale", f"--socket={TAILSCALE_SOCKET}", "ip", "-4"],
        capture_output=True,
        text=True,
    )
    ts_ip = ip_res.stdout.strip().splitlines()[0] if ip_res.returncode == 0 and ip_res.stdout.strip() else "<未知IP>"

    log("=" * 60)
    log("🎉 Tailscale 组网直连已就绪（无代理超时限制）！")
    log(f"🔗 Tailscale IP 地址: http://{ts_ip}:{port}")
    log(f"👉 异步任务接口 (POST): http://{ts_ip}:{port}/tasks")
    log(f"👉 OpenAI 兼容接口 (IP): http://{ts_ip}:{port}/v1/images/generations")
    log(f"👉 OpenAI 兼容接口 (MagicDNS): http://{hostname}:{port}/v1/images/generations")
    log("=" * 60)
    return daemon_proc


def stream_tailscale_logs(
    daemon_proc: subprocess.Popen,
    server_proc: subprocess.Popen,
    gateway_proc: Optional[subprocess.Popen] = None,
) -> None:
    """Keep Tailscale, gateway, and sd-server running until interrupted."""
    try:
        print("[tailscale] 服务运行中。如需停止，请点击单元格左侧「停止」按钮或按 Ctrl+C。\n", flush=True)
        while server_proc.poll() is None and daemon_proc.poll() is None:
            if gateway_proc is not None and gateway_proc.poll() is not None:
                print(f"\n[gateway] ⚠️ 心跳中继网关已退出 (code={gateway_proc.returncode})，请检查 gateway.log。", flush=True)
                break
            time.sleep(2)
        if server_proc.poll() is not None:
            print(f"\n[server] ⚠️ sd-server 已退出 (code={server_proc.returncode})，请检查 sd_server.log。", flush=True)
        if daemon_proc.poll() is not None:
            print(f"\n[tailscale] ⚠️ tailscaled 已退出 (code={daemon_proc.returncode})。", flush=True)
    except KeyboardInterrupt:
        print("\n[tailscale] 检测到停止信号，正在注销临时节点并关闭服务...", flush=True)
    finally:
        subprocess.run(
            ["tailscale", f"--socket={TAILSCALE_SOCKET}", "logout"],
            capture_output=True,
            text=True,
        )
        _terminate_all([daemon_proc, gateway_proc, server_proc])
        print("[tailscale] API 服务、心跳网关与 Tailscale 已安全关闭。", flush=True)
