"""CLI entry point for running stable-diffusion.cpp API server on Kaggle, Colab, or any Linux GPU host."""

import argparse
import copy
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

SD_DIR = Path(__file__).resolve().parent
if str(SD_DIR) not in sys.path:
    sys.path.insert(0, str(SD_DIR))

from src.downloader import download_sd_assets, resolve_models_dir  # noqa: E402
from src.gateway import start_gateway_process  # noqa: E402
from src.models import (  # noqa: E402
    PARAM_SPECS,
    format_model_summary,
    load_models_config,
    merge_model_params,
    parse_kv_overrides,
)
from src.runtime import load_runtime_config, setup_runtime  # noqa: E402
from src.secrets_helper import get_tailscale_authkey  # noqa: E402
from src.server import build_server_command, cleanup_processes, start_sd_server  # noqa: E402
from src.tunnel import (  # noqa: E402
    start_tailscale_tunnel,
    start_tunnel,
    stream_tailscale_logs,
    stream_tunnel_logs,
)


def _resolve_model_choice(models_cfg: dict, model_arg: Optional[str]) -> Optional[str]:
    if not model_arg:
        return None
    models = models_cfg.get("models", {})
    if model_arg in models:
        return model_arg
    if model_arg.isdigit():
        keys = list(models.keys())
        idx = int(model_arg)
        if 0 <= idx < len(keys):
            return keys[idx]
        raise ValueError(f"模型编号 {idx} 超出范围（0~{len(keys) - 1}）。")
    raise ValueError(f"未在 models.json 中找到模型: {model_arg}（可用 --list 查看所有模型）。")


def _print_models_list(models_cfg: dict) -> None:
    models = models_cfg.get("models", {})
    print("可用生图预设模型列表:")
    for idx, name in enumerate(models.keys()):
        params = merge_model_params(models_cfg, name)
        desc = params.get("description", "")
        print(f"  [{idx}] {format_model_summary(name, params)}")
        if desc:
            print(f"      {desc}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Modular stable-diffusion.cpp API launcher with keepalive gateway for Kaggle, Colab, and Linux GPU servers."
    )
    parser.add_argument("--list", "-l", action="store_true", help="列出 models.json 中的所有预设模型并退出")
    parser.add_argument("--model", "-m", type=str, default=None, help="预设模型名称或编号（如 0 或 MOSS-Image-SFT-UD-Q4_K_XL）")
    parser.add_argument("--diffusion-url", type=str, default=None, help="自定义扩散模型 GGUF 下载地址")
    parser.add_argument("--llm-url", type=str, default=None, help="自定义文本编码器 (--llm) 下载地址")
    parser.add_argument("--llm-vision-url", type=str, default=None, help="自定义视觉投影 mmproj (--llm_vision) 下载地址")
    parser.add_argument("--vae-url", type=str, default=None, help="自定义 VAE 下载地址")
    parser.add_argument("--tokenizer-url", type=str, default=None, help="自定义外部 Tokenizer 下载地址")

    type_map = {"int": int, "float": float, "str": str, "choice": str}
    for spec in PARAM_SPECS:
        if not spec.cli_flags:
            continue
        kwargs: Dict[str, Any] = {
            "dest": spec.key,
            "default": None,
            "help": spec.help_text or f"覆盖 {spec.flag} 参数",
        }
        if spec.choices:
            kwargs["choices"] = list(spec.choices)
        else:
            kwargs["type"] = type_map.get(spec.value_type, str)
        parser.add_argument(*spec.cli_flags, **kwargs)

    parser.add_argument(
        "--set",
        dest="set_overrides",
        action="append",
        default=[],
        help="通用参数覆盖 key=value（可重复传入，支持任意 models.json 字段）",
    )
    parser.add_argument(
        "--extra-arg",
        dest="extra_args",
        action="append",
        default=[],
        help="附加 sd-server 原始参数（可重复传入）",
    )
    parser.add_argument("--host", type=str, default=None, help="监听地址（默认 127.0.0.1）")
    parser.add_argument("--port", "-p", type=int, default=None, help="对外网关端口（默认 8188）")
    parser.add_argument("--internal-port", type=int, default=None, help="sd-server 内部端口（默认 1234）")
    parser.add_argument("--heartbeat-interval", type=int, default=None, help="心跳间隔秒数（默认 10）")
    parser.add_argument("--no-gateway", action="store_true", help="禁用心跳中继网关，直接暴露 sd-server")
    parser.add_argument(
        "--tunnel",
        choices=["auto", "tailscale", "cloudflare", "none"],
        default="auto",
        help="穿透方式：auto（有 TS_AUTHKEY 则用 tailscale，否则 cloudflare）/ tailscale / cloudflare / none",
    )
    parser.add_argument("--ts-authkey", type=str, default=None, help="Tailscale Auth Key（默认读取 TS_AUTHKEY）")
    parser.add_argument("--ts-hostname", type=str, default="colab-sd", help="Tailscale 节点主机名（默认 colab-sd）")
    parser.add_argument("--cf-token", type=str, default=None, help="Cloudflare Tunnel Token（默认读取 CF_TUNNEL_TOKEN）")
    parser.add_argument("--cf-domain", type=str, default=None, help="Cloudflare 自定义域名提示（默认读取 CF_CUSTOM_DOMAIN）")
    parser.add_argument("--models-dir", type=str, default=None, help="模型下载目录（非 Colab 环境默认 ./models）")
    parser.add_argument("--runtime-dir", type=str, default=None, help="sd-server 运行时目录（非 Colab 环境默认 ./runtime）")
    parser.add_argument("--use-drive", action="store_true", help="启用 Google Drive 模型缓存（仅 Colab）")
    parser.add_argument("--download-only", action="store_true", help="仅准备运行时与下载模型，不启动服务")
    parser.add_argument("--no-verify", action="store_true", help="跳过 sd-server --help 验证")
    return parser


def main(argv: Optional[list] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    models_cfg = load_models_config()
    if args.list:
        _print_models_list(models_cfg)
        return 0

    if not args.model and not args.diffusion_url:
        parser.error("请通过 --model/-m 指定预设模型，或通过 --diffusion-url 指定自定义扩散模型地址（可用 --list 查看列表）。")

    runtime_cfg = copy.deepcopy(load_runtime_config())
    storage = runtime_cfg.setdefault("storage", {})
    is_colab = Path("/content").exists()

    if args.models_dir:
        storage["local_models_dir"] = args.models_dir
    elif not is_colab:
        storage["local_models_dir"] = str((Path.cwd() / "models").resolve())

    if args.runtime_dir:
        storage["runtime_dir"] = args.runtime_dir
    elif not is_colab:
        storage["runtime_dir"] = str((Path.cwd() / "runtime").resolve())

    model_name = _resolve_model_choice(models_cfg, args.model)
    overrides: Dict[str, Any] = {}
    for spec in PARAM_SPECS:
        if spec.cli_flags:
            val = getattr(args, spec.key, None)
            if val is not None:
                overrides[spec.key] = val
    for field_name, arg_val in (
        ("diffusion_model_url", args.diffusion_url),
        ("llm_url", args.llm_url),
        ("llm_vision_url", args.llm_vision_url),
        ("vae_url", args.vae_url),
        ("tokenizer_url", args.tokenizer_url),
    ):
        if arg_val is not None:
            overrides[field_name] = arg_val
    if args.set_overrides:
        overrides.update(parse_kv_overrides(args.set_overrides))

    params = merge_model_params(models_cfg, model_name, overrides=overrides)
    if args.extra_args:
        params["extra_args"] = list(params.get("extra_args") or []) + list(args.extra_args)

    runtime_info = setup_runtime(runtime_cfg, verify=not args.no_verify)
    models_dir = resolve_models_dir(runtime_cfg, use_google_drive=args.use_drive)
    assets = download_sd_assets(params, models_dir)

    if args.download_only:
        print(f"[cli] 下载完成: {assets}")
        return 0

    server_cfg = runtime_cfg.get("server", {})
    host = args.host or server_cfg.get("host", "127.0.0.1")
    public_port = args.port or int(server_cfg.get("port", 8188))
    internal_port = args.internal_port or int(server_cfg.get("internal_port", 1234))
    startup_timeout = int(server_cfg.get("startup_timeout", 300))
    gen_timeout = int(server_cfg.get("generation_timeout", 1800))
    hb_interval = args.heartbeat_interval or int(server_cfg.get("heartbeat_interval", 10))

    use_gateway = not args.no_gateway
    sd_port = internal_port if use_gateway else public_port

    tunnel_mode = args.tunnel
    if tunnel_mode == "auto":
        tunnel_mode = "tailscale" if (args.ts_authkey or get_tailscale_authkey()) else "cloudflare"

    cleanup_processes()
    sd_log_path = Path("sd_server.log")
    cmd = build_server_command(
        server_bin=Path(runtime_info["server_bin"]),
        assets=assets,
        params=params,
        host=host,
        port=sd_port,
    )
    server_proc = start_sd_server(
        cmd=cmd,
        ld_library_path=str(runtime_info["ld_library_path"]),
        host=host,
        port=sd_port,
        timeout=startup_timeout,
        log_path=sd_log_path,
    )

    gateway_proc = None
    if use_gateway:
        defaults = {
            "width": params.get("width", 1024),
            "height": params.get("height", 1024),
            "steps": params.get("steps", 8),
            "cfg_scale": params.get("cfg_scale", 1.0),
            "size_multiple": params.get("size_multiple", 16),
        }
        gateway_proc = start_gateway_process(
            listen_host=host,
            listen_port=public_port,
            backend_host=host,
            backend_port=sd_port,
            sd_log_path=sd_log_path,
            generation_timeout=gen_timeout,
            heartbeat_interval=hb_interval,
            model_name=model_name or "Custom",
            defaults=defaults,
        )

    if tunnel_mode == "tailscale":
        ts_proc = start_tailscale_tunnel(
            port=public_port,
            authkey=args.ts_authkey,
            hostname=args.ts_hostname,
            state_dir=Path(storage["runtime_dir"]) / "tailscale",
        )
        stream_tailscale_logs(ts_proc, server_proc, gateway_proc=gateway_proc)
    elif tunnel_mode == "cloudflare":
        cf_proc = start_tunnel(
            port=public_port,
            tunnel_token=args.cf_token,
            custom_domain=args.cf_domain,
        )
        stream_tunnel_logs(cf_proc, server_proc, gateway_proc=gateway_proc)
    else:
        print(f"[cli] 本地服务运行中: http://{host}:{public_port} (按 Ctrl+C 停止)")
        try:
            while server_proc.poll() is None:
                if gateway_proc is not None and gateway_proc.poll() is not None:
                    print(f"[cli] ⚠️ gateway 已退出 (code={gateway_proc.returncode})")
                    break
                time.sleep(2)
        except KeyboardInterrupt:
            print("\n[cli] 正在关闭服务...")
        finally:
            if gateway_proc is not None:
                gateway_proc.terminate()
            server_proc.terminate()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
