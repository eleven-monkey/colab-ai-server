"""Interactive ipywidgets configuration panel and main-thread Colab launcher for sd-server."""

import json
import shlex
from pathlib import Path
from typing import Any, Dict, Optional

import ipywidgets as widgets
from IPython.display import clear_output, display

from .downloader import download_sd_assets, resolve_models_dir
from .gateway import start_gateway_process
from .models import load_models_config, merge_model_params
from .runtime import load_runtime_config
from .secrets_helper import get_cloudflare_config, get_tailscale_authkey
from .server import build_server_command, cleanup_processes, start_sd_server
from .tunnel import (
    start_tailscale_tunnel,
    start_tunnel,
    stream_tailscale_logs,
    stream_tunnel_logs,
)

CUSTOM_OPTION = "自定义 URL (Custom)"
TUNNEL_CLOUDFLARE = "Cloudflare Tunnel (HTTP/2 + 心跳保活网关)"
TUNNEL_TAILSCALE = "Tailscale (直连组网，无超时限制)"


def _print_flush(msg: str) -> None:
    print(msg, flush=True)


def get_selection_file(runtime_cfg: Optional[dict] = None) -> Path:
    """Return path to the persisted UI selection JSON outside the git repo."""
    cfg = runtime_cfg or load_runtime_config()
    runtime_dir = Path(cfg.get("storage", {}).get("runtime_dir", "/content/runtime"))
    return runtime_dir / "selected_sd_run.json"


def render_config_ui() -> Dict[str, Any]:
    """Render an ipywidgets SD model/parameter selector and persist changes to JSON."""
    runtime_cfg = load_runtime_config()
    models_cfg = load_models_config()

    models_dict = models_cfg.get("models", {})
    model_names = list(models_dict.keys()) + [CUSTOM_OPTION]
    server_cfg = runtime_cfg.get("server", {})
    default_port = int(server_cfg.get("port", 8188))
    default_internal_port = int(server_cfg.get("internal_port", 1234))
    default_hb = int(server_cfg.get("heartbeat_interval", 10))

    secret_cf = get_cloudflare_config()
    has_cf_token = bool(secret_cf.get("tunnel_token"))
    has_ts_key = bool(get_tailscale_authkey())

    model_dropdown = widgets.Dropdown(
        options=model_names,
        value=model_names[0],
        description="选择模型:",
        layout=widgets.Layout(width="95%"),
    )
    sync_html = widgets.HTML(value="")
    desc_html = widgets.HTML(value="")

    custom_diffusion_url = widgets.Text(
        value="",
        placeholder="https://huggingface.co/.../diffusion.gguf",
        description="扩散模型:",
        layout=widgets.Layout(width="95%"),
    )
    custom_llm_url = widgets.Text(
        value="",
        placeholder="可选: https://huggingface.co/.../text_encoder.gguf",
        description="文本编码器:",
        layout=widgets.Layout(width="95%"),
    )
    custom_llm_vision_url = widgets.Text(
        value="",
        placeholder="可选: https://huggingface.co/.../mmproj.gguf (图片编辑/多图参考)",
        description="视觉投影:",
        layout=widgets.Layout(width="95%"),
    )
    custom_vae_url = widgets.Text(
        value="",
        placeholder="可选: https://huggingface.co/.../vae.safetensors",
        description="VAE URL:",
        layout=widgets.Layout(width="95%"),
    )
    custom_tokenizer_url = widgets.Text(
        value="",
        placeholder="可选: https://huggingface.co/.../tokenizer.json",
        description="Tokenizer:",
        layout=widgets.Layout(width="95%"),
    )
    custom_box = widgets.VBox([custom_diffusion_url, custom_llm_url, custom_llm_vision_url, custom_vae_url, custom_tokenizer_url])

    steps_input = widgets.IntText(value=8, description="默认步数:", layout=widgets.Layout(width="200px"))
    cfg_input = widgets.FloatText(value=3.0, description="默认 CFG:", layout=widgets.Layout(width="200px"))
    port_input = widgets.IntText(value=default_port, description="对外端口:", layout=widgets.Layout(width="200px"))
    hb_input = widgets.IntText(value=default_hb, description="心跳(秒):", layout=widgets.Layout(width="200px"))
    gateway_checkbox = widgets.Checkbox(value=True, description="启用心跳中继网关（支持 /tasks 异步轮询与 /v1 心跳）")
    disk_params_checkbox = widgets.Checkbox(
        value=True,
        description="低显存按需从磁盘加载权重 (--params-backend disk，Colab Free 推荐)",
    )
    drive_checkbox = widgets.Checkbox(value=False, description="使用 Google Drive 缓存模型")

    extra_args_input = widgets.Text(
        value="",
        placeholder="可选: 附加 sd-server 参数，如 --diffusion-fa --rng cpu",
        description="附加参数:",
        layout=widgets.Layout(width="95%"),
    )

    tunnel_dropdown = widgets.Dropdown(
        options=[TUNNEL_CLOUDFLARE, TUNNEL_TAILSCALE],
        value=TUNNEL_TAILSCALE if has_ts_key and not has_cf_token else TUNNEL_CLOUDFLARE,
        description="连接方式:",
        layout=widgets.Layout(width="95%"),
    )

    cf_status = (
        "<span style='color:green'>已从 Colab Secrets 读取 CF_TUNNEL_TOKEN</span>"
        if has_cf_token
        else "<span style='color:#b36b00'>未检测到 CF_TUNNEL_TOKEN（将使用随机 trycloudflare.com 域名）</span>"
    )
    cf_hint = widgets.HTML(value=f"<b>Cloudflare 隧道:</b> {cf_status}")
    cf_token_override = widgets.Password(
        value="",
        placeholder="留空则优先使用 Colab Secrets 中的 CF_TUNNEL_TOKEN",
        description="Token 覆盖:",
        layout=widgets.Layout(width="95%"),
    )
    cf_domain_override = widgets.Text(
        value=secret_cf.get("custom_domain", ""),
        placeholder="https://your-domain.example.com (可选)",
        description="自定义域名:",
        layout=widgets.Layout(width="95%"),
    )
    cf_box = widgets.VBox([cf_hint, cf_token_override, cf_domain_override])

    ts_status = (
        "<span style='color:green'>已从 Colab Secrets 读取 TS_AUTHKEY</span>"
        if has_ts_key
        else "<span style='color:#b36b00'>未检测到 TS_AUTHKEY（请在 Colab Secrets 配置或在下方临时输入）</span>"
    )
    ts_hint = widgets.HTML(value=f"<b>Tailscale:</b> {ts_status}")
    ts_key_override = widgets.Password(
        value="",
        placeholder="留空则优先使用 Colab Secrets 中的 TS_AUTHKEY",
        description="TS Key:",
        layout=widgets.Layout(width="95%"),
    )
    ts_hostname = widgets.Text(
        value="colab-sd",
        placeholder="colab-sd",
        description="节点主机名:",
        layout=widgets.Layout(width="300px"),
    )
    ts_box = widgets.VBox([ts_hint, ts_key_override, ts_hostname])

    ui_state: Dict[str, Any] = {
        "model_names": model_names,
        "model_dropdown": model_dropdown,
        "custom_diffusion_url": custom_diffusion_url,
        "custom_llm_url": custom_llm_url,
        "custom_llm_vision_url": custom_llm_vision_url,
        "custom_vae_url": custom_vae_url,
        "custom_tokenizer_url": custom_tokenizer_url,
        "steps_input": steps_input,
        "cfg_input": cfg_input,
        "port_input": port_input,
        "hb_input": hb_input,
        "gateway_checkbox": gateway_checkbox,
        "disk_params_checkbox": disk_params_checkbox,
        "drive_checkbox": drive_checkbox,
        "extra_args_input": extra_args_input,
        "tunnel_dropdown": tunnel_dropdown,
        "cf_token_override": cf_token_override,
        "cf_domain_override": cf_domain_override,
        "ts_key_override": ts_key_override,
        "ts_hostname": ts_hostname,
        "selected_model": model_names[0],
        "internal_port": default_internal_port,
    }

    selection_path = get_selection_file(runtime_cfg)
    syncing = {"active": False}

    def _sync_tunnel_visibility() -> None:
        is_ts = tunnel_dropdown.value == TUNNEL_TAILSCALE
        ts_box.layout.display = "flex" if is_ts else "none"
        cf_box.layout.display = "none" if is_ts else "flex"

    def _save_selection() -> None:
        choice = model_dropdown.value
        mode = "tailscale" if tunnel_dropdown.value == TUNNEL_TAILSCALE else "cloudflare"
        payload = {
            "model_name": choice,
            "model_index": model_names.index(choice) if choice in model_names else 0,
            "steps": int(steps_input.value),
            "cfg_scale": float(cfg_input.value),
            "port": int(port_input.value),
            "heartbeat_interval": int(hb_input.value),
            "use_gateway": bool(gateway_checkbox.value),
            "disk_params": bool(disk_params_checkbox.value),
            "use_drive": bool(drive_checkbox.value),
            "extra_args": extra_args_input.value,
            "tunnel_mode": mode,
            "cf_domain": cf_domain_override.value,
            "ts_hostname": ts_hostname.value,
            "custom_diffusion_url": custom_diffusion_url.value,
            "custom_llm_url": custom_llm_url.value,
            "custom_llm_vision_url": custom_llm_vision_url.value,
            "custom_vae_url": custom_vae_url.value,
            "custom_tokenizer_url": custom_tokenizer_url.value,
        }
        selection_path.parent.mkdir(parents=True, exist_ok=True)
        selection_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        ui_state["selected_model"] = choice
        idx = payload["model_index"]
        sync_html.value = f"<small style='color:#2a7'>✔ 已选择 <b>[{idx}] {choice}</b>（已保存，可直接运行第 4 单元格）</small>"

    def _apply_model_defaults(choice: str) -> None:
        is_custom = choice == CUSTOM_OPTION
        custom_box.layout.display = "flex" if is_custom else "none"
        if is_custom:
            desc_html.value = "<i>自定义模型模式：请填写至少 Diffusion Model GGUF URL。</i>"
        else:
            params = merge_model_params(models_cfg, choice)
            desc_html.value = f"<b>模型说明:</b> {params.get('description', '')}"
            syncing["active"] = True
            try:
                steps_input.value = int(params.get("steps", 8))
                cfg_input.value = float(params.get("cfg_scale", 1.0))
                disk_params_checkbox.value = (
                    params.get("params_backend") == "disk"
                    or (params.get("args") or {}).get("--params-backend") == "disk"
                )
            finally:
                syncing["active"] = False
        _save_selection()

    def _on_model_change(change: dict) -> None:
        if change.get("name") == "value" and not syncing["active"]:
            _apply_model_defaults(str(change["new"]))

    def _on_any_change(change: dict) -> None:
        if change.get("name") == "value" and not syncing["active"]:
            _sync_tunnel_visibility()
            _save_selection()

    model_dropdown.observe(_on_model_change, names="value")
    for w in (
        steps_input,
        cfg_input,
        port_input,
        hb_input,
        gateway_checkbox,
        disk_params_checkbox,
        drive_checkbox,
        extra_args_input,
        tunnel_dropdown,
        cf_domain_override,
        ts_hostname,
        custom_diffusion_url,
        custom_llm_url,
        custom_llm_vision_url,
        custom_vae_url,
        custom_tokenizer_url,
    ):
        w.observe(_on_any_change, names="value")

    _sync_tunnel_visibility()
    _apply_model_defaults(model_dropdown.value)

    panel = widgets.VBox(
        [
            widgets.HTML("<h3>SD.cpp 生图 API 配置面板</h3>"),
            model_dropdown,
            sync_html,
            desc_html,
            custom_box,
            widgets.HBox([steps_input, cfg_input, port_input, hb_input], layout=widgets.Layout(flex_flow="row wrap")),
            gateway_checkbox,
            disk_params_checkbox,
            drive_checkbox,
            extra_args_input,
            tunnel_dropdown,
            cf_box,
            ts_box,
        ]
    )
    display(panel)
    return ui_state


def start_from_ui(
    runtime_info: Dict[str, Any],
    ui_state: Optional[Dict[str, Any]] = None,
    model_index: Optional[int] = None,
) -> None:
    """Download selected SD assets, launch sd-server + heartbeat gateway + tunnel."""
    clear_output(wait=True)
    runtime_cfg = load_runtime_config()
    models_cfg = load_models_config()
    server_cfg = runtime_cfg.get("server", {})
    models_list = list(models_cfg.get("models", {}).keys()) + [CUSTOM_OPTION]

    saved: Dict[str, Any] = {}
    sel_path = get_selection_file(runtime_cfg)
    if sel_path.exists():
        try:
            saved = json.loads(sel_path.read_text(encoding="utf-8"))
        except Exception:
            saved = {}

    if model_index is not None:
        if 0 <= model_index < len(models_list):
            choice = models_list[model_index]
        else:
            raise ValueError(f"MODEL_INDEX={model_index} 超出范围（0~{len(models_list) - 1}）。")
    elif saved.get("model_name") in models_list:
        choice = saved["model_name"]
    elif ui_state and ui_state.get("model_dropdown"):
        choice = ui_state["model_dropdown"].value
    else:
        choice = models_list[0]

    overrides: Dict[str, Any] = {
        "steps": int(saved.get("steps", ui_state["steps_input"].value if ui_state else 8)),
        "cfg_scale": float(saved.get("cfg_scale", ui_state["cfg_input"].value if ui_state else 1.0)),
    }
    extra_text = str(saved.get("extra_args", ui_state["extra_args_input"].value if ui_state else "")).strip()
    if extra_text:
        overrides["extra_args"] = shlex.split(extra_text)

    if choice == CUSTOM_OPTION:
        overrides["diffusion_model_url"] = (
            saved.get("custom_diffusion_url")
            or (ui_state["custom_diffusion_url"].value if ui_state else "")
        )
        overrides["llm_url"] = saved.get("custom_llm_url") or (ui_state["custom_llm_url"].value if ui_state else "")
        overrides["llm_vision_url"] = (
            saved.get("custom_llm_vision_url")
            or (ui_state["custom_llm_vision_url"].value if ui_state else "")
        )
        overrides["vae_url"] = saved.get("custom_vae_url") or (ui_state["custom_vae_url"].value if ui_state else "")
        overrides["tokenizer_url"] = (
            saved.get("custom_tokenizer_url")
            or (ui_state["custom_tokenizer_url"].value if ui_state else "")
        )
        model_name = None
    else:
        model_name = choice

    params = merge_model_params(models_cfg, model_name, overrides=overrides)
    if "disk_params" in saved:
        use_disk = bool(saved["disk_params"])
    elif ui_state and ui_state.get("disk_params_checkbox") is not None:
        use_disk = bool(ui_state["disk_params_checkbox"].value)
    else:
        use_disk = None
    if use_disk is True:
        params["params_backend"] = "disk"
        if isinstance(params.get("args"), dict):
            params["args"].pop("--params-backend", None)
    elif use_disk is False:
        if params.get("params_backend") == "disk":
            params.pop("params_backend", None)
        if isinstance(params.get("args"), dict) and params["args"].get("--params-backend") == "disk":
            params["args"].pop("--params-backend", None)
    use_drive = bool(saved.get("use_drive", ui_state["drive_checkbox"].value if ui_state else False))
    use_gateway = bool(saved.get("use_gateway", ui_state["gateway_checkbox"].value if ui_state else True))
    public_port = int(saved.get("port", ui_state["port_input"].value if ui_state else server_cfg.get("port", 8188)))
    hb_interval = int(
        saved.get("heartbeat_interval", ui_state["hb_input"].value if ui_state else server_cfg.get("heartbeat_interval", 10))
    )
    internal_port = int(server_cfg.get("internal_port", 1234))
    host = server_cfg.get("host", "127.0.0.1")
    startup_timeout = int(server_cfg.get("startup_timeout", 300))
    gen_timeout = int(server_cfg.get("generation_timeout", 1800))

    tunnel_mode = saved.get("tunnel_mode")
    if not tunnel_mode and ui_state:
        tunnel_mode = "tailscale" if ui_state["tunnel_dropdown"].value == TUNNEL_TAILSCALE else "cloudflare"
    tunnel_mode = tunnel_mode or "cloudflare"

    _print_flush(f"[ui] 已选择模型: {choice}")
    models_dir = resolve_models_dir(runtime_cfg, use_google_drive=use_drive)
    assets = download_sd_assets(params, models_dir, log=_print_flush)

    cleanup_processes()
    sd_port = internal_port if use_gateway else public_port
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
        log=_print_flush,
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
            log=_print_flush,
        )

    if tunnel_mode == "tailscale":
        ts_key = ui_state["ts_key_override"].value.strip() if ui_state else ""
        ts_host = (saved.get("ts_hostname") or (ui_state["ts_hostname"].value if ui_state else "colab-sd")).strip()
        ts_proc = start_tailscale_tunnel(
            port=public_port,
            authkey=ts_key or None,
            hostname=ts_host or "colab-sd",
            state_dir=Path(runtime_cfg["storage"]["runtime_dir"]) / "tailscale",
            log=_print_flush,
        )
        stream_tailscale_logs(ts_proc, server_proc, gateway_proc=gateway_proc)
    else:
        cf_token = ui_state["cf_token_override"].value.strip() if ui_state else ""
        cf_domain = (saved.get("cf_domain") or (ui_state["cf_domain_override"].value if ui_state else "")).strip()
        cf_proc = start_tunnel(
            port=public_port,
            tunnel_token=cf_token or None,
            custom_domain=cf_domain or None,
            log=_print_flush,
        )
        stream_tunnel_logs(cf_proc, server_proc, gateway_proc=gateway_proc)
