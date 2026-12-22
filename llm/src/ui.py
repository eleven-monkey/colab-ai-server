"""Interactive ipywidgets configuration panel and main-thread Colab launcher."""

import json
import shlex
from pathlib import Path
from typing import Any, Dict, List, Optional

import ipywidgets as widgets
from IPython.display import clear_output, display

from .downloader import download_model_assets, resolve_models_dir
from .models import (
    PARAM_SPEC_MAP,
    coerce_param_value,
    get_ui_param_keys,
    load_models_config,
    merge_model_params,
)
from .runtime import load_runtime_config
from .secrets_helper import get_cloudflare_config, get_tailscale_authkey
from .server import build_server_command, cleanup_processes, start_llama_server
from .tunnel import (
    start_tailscale_tunnel,
    start_tunnel,
    stream_tailscale_logs,
    stream_tunnel_logs,
)

CUSTOM_OPTION = "自定义 URL (Custom)"
REASONING_EFFORT_AUTO = "跟随预设"
TUNNEL_TAILSCALE = "Tailscale (直连组网，无8分钟超时)"
TUNNEL_CLOUDFLARE = "Cloudflare Tunnel (HTTP/2)"

# Optional model-specific parameter keys rendered dynamically based on the selected model.
MODEL_PARAM_KEYS: List[str] = [
    "n_cpu_moe",
    "reasoning_effort",
    "reasoning_budget",
    "presence_penalty",
]


def _print_flush(msg: str) -> None:
    print(msg, flush=True)


def get_selection_file(runtime_cfg: Optional[dict] = None) -> Path:
    """Return path to the persisted UI selection JSON outside the git repo."""
    cfg = runtime_cfg or load_runtime_config()
    runtime_dir = Path(cfg.get("storage", {}).get("runtime_dir", "/content/runtime"))
    return runtime_dir / "selected_run.json"


def _create_param_widget(key: str) -> widgets.Widget:
    """Create an ipywidgets control for a declarative parameter key."""
    if key == "reasoning_effort":
        return widgets.Dropdown(
            options=[REASONING_EFFORT_AUTO, "off", "low", "medium", "high", "xhigh"],
            value=REASONING_EFFORT_AUTO,
            description="思考强度:",
            layout=widgets.Layout(width="220px"),
        )
    spec = PARAM_SPEC_MAP[key]
    return widgets.Text(
        value="",
        placeholder=spec.placeholder,
        description=spec.label,
        layout=widgets.Layout(width=spec.ui_width),
    )


def _read_param_widget_value(key: str, widget: widgets.Widget) -> Any:
    """Read and coerce a widget value into its normalized JSON/override representation."""
    if key == "reasoning_effort":
        return None if widget.value == REASONING_EFFORT_AUTO else str(widget.value)
    return coerce_param_value(key, widget.value)


def _set_param_widget_value(key: str, widget: widgets.Widget, params: dict) -> None:
    """Populate a widget value from merged model parameters."""
    if key == "reasoning_effort":
        kwargs = params.get("chat_template_kwargs")
        effort_val = kwargs.get("reasoning_effort") if isinstance(kwargs, dict) else None
        if params.get("reasoning") == "off":
            widget.value = "off"
        elif effort_val in widget.options:
            widget.value = effort_val
        else:
            widget.value = REASONING_EFFORT_AUTO
        return
    val = params.get(key)
    widget.value = "" if val is None else str(val)


def _build_overrides(
    raw_params: Dict[str, Any],
    ctx_size: Any,
    extra_args_str: str = "",
) -> Dict[str, Any]:
    """Build merge_model_params overrides from saved JSON or live UI values."""
    overrides: Dict[str, Any] = {"ctx_size": int(ctx_size)}
    for key in MODEL_PARAM_KEYS:
        val = raw_params.get(key)
        if val is None or (isinstance(val, str) and val.strip() == ""):
            continue
        if key == "reasoning_effort":
            if val == "off":
                overrides["reasoning"] = "off"
            elif val != REASONING_EFFORT_AUTO:
                overrides["reasoning"] = "auto"
                overrides["chat_template_kwargs"] = {"reasoning_effort": val}
        else:
            overrides[key] = coerce_param_value(key, val)

    extra_text = (extra_args_str or "").strip()
    if extra_text:
        overrides["extra_args"] = shlex.split(extra_text)
    return overrides


def render_config_ui() -> Dict[str, Any]:
    """Render an ipywidgets model/parameter selector and persist changes to JSON."""
    runtime_cfg = load_runtime_config()
    models_cfg = load_models_config()

    models_dict = models_cfg.get("models", {})
    model_names = list(models_dict.keys()) + [CUSTOM_OPTION]
    default_port = int(runtime_cfg.get("server", {}).get("port", 8188))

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

    custom_model_url = widgets.Text(
        value="",
        placeholder="https://huggingface.co/.../model.gguf",
        description="模型 URL:",
        layout=widgets.Layout(width="95%"),
    )
    custom_mmproj_url = widgets.Text(
        value="",
        placeholder="可选: https://huggingface.co/.../mmproj.gguf",
        description="MMProj URL:",
        layout=widgets.Layout(width="95%"),
    )
    custom_box = widgets.VBox([custom_model_url, custom_mmproj_url])

    ctx_input = widgets.IntText(value=32768, description="上下文 (-c):", layout=widgets.Layout(width="240px"))
    port_input = widgets.IntText(value=default_port, description="端口:", layout=widgets.Layout(width="200px"))

    param_widgets: Dict[str, widgets.Widget] = {
        key: _create_param_widget(key) for key in MODEL_PARAM_KEYS
    }
    model_params_box = widgets.HBox(
        list(param_widgets.values()),
        layout=widgets.Layout(flex_flow="row wrap"),
    )
    extra_args_input = widgets.Text(
        value="",
        placeholder="可选: 覆盖 extra_args，如 --jinja --timeout 3600",
        description="附加参数:",
        layout=widgets.Layout(width="95%"),
    )
    drive_checkbox = widgets.Checkbox(value=False, description="使用 Google Drive 缓存模型")

    tunnel_dropdown = widgets.Dropdown(
        options=[TUNNEL_TAILSCALE, TUNNEL_CLOUDFLARE],
        value=TUNNEL_TAILSCALE if has_ts_key else TUNNEL_CLOUDFLARE,
        description="连接方式:",
        layout=widgets.Layout(width="95%"),
    )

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
        value="colab-llm",
        placeholder="colab-llm",
        description="节点主机名:",
        layout=widgets.Layout(width="300px"),
    )
    ts_box = widgets.VBox([ts_hint, ts_key_override, ts_hostname])

    cf_status = (
        "<span style='color:green'>已从 Colab Secrets 读取 CF_TUNNEL_TOKEN</span>"
        if has_cf_token
        else "<span style='color:#b36b00'>未检测到 CF_TUNNEL_TOKEN（将使用随机临时域名，或在下方临时输入）</span>"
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

    ui_state: Dict[str, Any] = {
        "model_names": model_names,
        "model_dropdown": model_dropdown,
        "custom_model_url": custom_model_url,
        "custom_mmproj_url": custom_mmproj_url,
        "ctx_input": ctx_input,
        "port_input": port_input,
        "param_widgets": param_widgets,
        "extra_args_input": extra_args_input,
        "drive_checkbox": drive_checkbox,
        "tunnel_dropdown": tunnel_dropdown,
        "ts_key_override": ts_key_override,
        "ts_hostname": ts_hostname,
        "cf_token_override": cf_token_override,
        "cf_domain_override": cf_domain_override,
        "selected_model": model_names[0],
    }

    selection_path = get_selection_file(runtime_cfg)
    syncing_state = {"active": False}

    def _sync_tunnel_visibility() -> None:
        is_ts = tunnel_dropdown.value == TUNNEL_TAILSCALE
        ts_box.layout.display = "flex" if is_ts else "none"
        cf_box.layout.display = "none" if is_ts else "flex"

    def _save_selection() -> None:
        choice = model_dropdown.value
        mode = "tailscale" if tunnel_dropdown.value == TUNNEL_TAILSCALE else "cloudflare"
        payload: Dict[str, Any] = {
            "model_name": choice,
            "is_custom": choice == CUSTOM_OPTION,
            "custom_model_url": custom_model_url.value.strip(),
            "custom_mmproj_url": custom_mmproj_url.value.strip(),
            "ctx_size": int(ctx_input.value),
            "port": int(port_input.value),
            "extra_args": extra_args_input.value.strip(),
            "use_google_drive": bool(drive_checkbox.value),
            "tunnel_mode": mode,
            "ts_hostname": ts_hostname.value.strip() or "colab-llm",
            "cf_domain_override": cf_domain_override.value.strip(),
        }
        for key, widget in param_widgets.items():
            # Only persist controls that are visible for the active model
            if widget.layout.display != "none":
                payload[key] = _read_param_widget_value(key, widget)
            else:
                payload[key] = None

        selection_path.parent.mkdir(parents=True, exist_ok=True)
        selection_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        sync_html.value = (
            f"<span style='color:green'>✔ 已同步并保存配置: <b>{choice}</b> ({mode})</span> "
            f"<code>{selection_path}</code>"
        )

    def _sync_fields_from_selection(*_args) -> None:
        syncing_state["active"] = True
        try:
            choice = model_dropdown.value
            ui_state["selected_model"] = choice
            is_custom = choice == CUSTOM_OPTION
            custom_box.layout.display = "flex" if is_custom else "none"

            model_entry = None if is_custom else models_dict[choice]
            params = merge_model_params(models_cfg, None if is_custom else choice)
            ctx_input.value = int(params.get("ctx_size") or 32768)
            extra_args_input.value = ""

            visible_keys = set(get_ui_param_keys(model_entry, params))
            any_visible = False
            for key, widget in param_widgets.items():
                is_visible = key in visible_keys
                widget.layout.display = "flex" if is_visible else "none"
                if is_visible:
                    any_visible = True
                _set_param_widget_value(key, widget, params)
            model_params_box.layout.display = "flex" if any_visible else "none"

            if is_custom:
                desc_html.value = "<i>自定义模式：请在下方填写 GGUF 下载地址。</i>"
            else:
                desc = params.get("description", "")
                has_mmproj = "是" if params.get("mmproj_url") else "否"
                desc_html.value = f"<b>说明:</b> {desc} &nbsp;|&nbsp; <b>多模态 (mmproj):</b> {has_mmproj}"
        finally:
            syncing_state["active"] = False

        _save_selection()

    def _on_param_change(*_args) -> None:
        if syncing_state["active"]:
            return
        _sync_tunnel_visibility()
        _save_selection()

    model_dropdown.observe(_sync_fields_from_selection, names="value")
    for w in (
        custom_model_url,
        custom_mmproj_url,
        ctx_input,
        port_input,
        *param_widgets.values(),
        extra_args_input,
        drive_checkbox,
        tunnel_dropdown,
        ts_hostname,
        cf_domain_override,
    ):
        w.observe(_on_param_change, names="value")

    _sync_tunnel_visibility()
    _sync_fields_from_selection()

    panel = widgets.VBox(
        [
            widgets.HTML("<h3>1) 选择模型与运行参数（选好后运行下一个单元格启动）</h3>"),
            model_dropdown,
            sync_html,
            desc_html,
            custom_box,
            widgets.HBox([ctx_input, port_input]),
            model_params_box,
            extra_args_input,
            drive_checkbox,
            tunnel_dropdown,
            ts_box,
            cf_box,
        ]
    )
    try:
        from google.colab import output as colab_output  # type: ignore

        colab_output.enable_custom_widget_manager()
    except Exception:
        pass

    clear_output(wait=True)
    display(panel)
    print("可用模型编号（若 Colab 控件未同步，可在第 4 单元格填 MODEL_INDEX）：")
    for idx, name in enumerate(model_names):
        print(f"  [{idx}] {name}")
    return ui_state


def start_from_ui(
    runtime_info: Dict[str, Any],
    ui_state: Optional[Dict[str, Any]] = None,
    model_name: Optional[str] = None,
    model_index: Optional[int] = None,
) -> None:
    """Run download, llama-server, and selected tunnel (Tailscale or Cloudflare) on main thread."""
    runtime_cfg = load_runtime_config()
    models_cfg = load_models_config()
    default_host = runtime_cfg.get("server", {}).get("host", "127.0.0.1")
    startup_timeout = int(runtime_cfg.get("server", {}).get("startup_timeout", 180))

    selection_path = get_selection_file(runtime_cfg)
    saved_cfg: Optional[dict] = None
    if selection_path.exists():
        try:
            saved_cfg = json.loads(selection_path.read_text(encoding="utf-8"))
        except Exception as exc:
            _print_flush(f"[ui] 读取已保存配置失败，将回退到内存状态: {exc}")

    model_keys = list(models_cfg.get("models", {}).keys())
    if model_index is not None and model_index >= 0:
        if model_index >= len(model_keys):
            raise ValueError(f"MODEL_INDEX={model_index} 超出范围（0~{len(model_keys) - 1}）。")
        model_name = model_keys[model_index]

    cf_token_val = (ui_state["cf_token_override"].value.strip() or None) if ui_state else None
    ts_key_val = (ui_state["ts_key_override"].value.strip() or None) if ui_state else None

    default_mode = "tailscale" if get_tailscale_authkey() else "cloudflare"
    if saved_cfg is not None:
        tunnel_mode = saved_cfg.get("tunnel_mode", default_mode)
        ts_hostname = (saved_cfg.get("ts_hostname") or "colab-llm").strip()
    elif ui_state is not None:
        tunnel_mode = "tailscale" if ui_state["tunnel_dropdown"].value == TUNNEL_TAILSCALE else "cloudflare"
        ts_hostname = ui_state["ts_hostname"].value.strip() or "colab-llm"
    else:
        tunnel_mode = default_mode
        ts_hostname = "colab-llm"

    if model_name is not None:
        choice = model_name
        is_custom = False
        overrides: Dict[str, Any] = {}
        use_drive = bool(saved_cfg.get("use_google_drive", False)) if saved_cfg else (bool(ui_state["drive_checkbox"].value) if ui_state else False)
        port = int(saved_cfg.get("port", 8188)) if saved_cfg else (int(ui_state["port_input"].value) if ui_state else int(runtime_cfg.get("server", {}).get("port", 8188)))
        domain_val = ((saved_cfg.get("cf_domain_override") or "").strip() or None) if saved_cfg else ((ui_state["cf_domain_override"].value.strip() or None) if ui_state else None)
        custom_m_url = ""
        custom_mm_url = ""
    elif saved_cfg is not None:
        _print_flush(f"[ui] 已加载配置文件: {selection_path}")
        choice = saved_cfg["model_name"]
        is_custom = bool(saved_cfg.get("is_custom", choice == CUSTOM_OPTION))
        overrides = _build_overrides(
            saved_cfg,
            ctx_size=saved_cfg.get("ctx_size", 32768),
            extra_args_str=saved_cfg.get("extra_args", ""),
        )
        use_drive = bool(saved_cfg.get("use_google_drive", False))
        port = int(saved_cfg.get("port", 8188))
        domain_val = (saved_cfg.get("cf_domain_override") or "").strip() or None
        custom_m_url = (saved_cfg.get("custom_model_url") or "").strip()
        custom_mm_url = (saved_cfg.get("custom_mmproj_url") or "").strip()
    elif ui_state is not None:
        choice = ui_state["model_dropdown"].value or ui_state.get("selected_model")
        is_custom = choice == CUSTOM_OPTION
        live_params = {
            key: _read_param_widget_value(key, widget)
            for key, widget in ui_state["param_widgets"].items()
            if widget.layout.display != "none"
        }
        overrides = _build_overrides(
            live_params,
            ctx_size=ui_state["ctx_input"].value,
            extra_args_str=ui_state["extra_args_input"].value,
        )
        use_drive = bool(ui_state["drive_checkbox"].value)
        port = int(ui_state["port_input"].value)
        domain_val = ui_state["cf_domain_override"].value.strip() or None
        custom_m_url = ui_state["custom_model_url"].value.strip()
        custom_mm_url = ui_state["custom_mmproj_url"].value.strip()
    else:
        raise ValueError("请先运行第 3 单元格生成配置，或直接传入 model_name / MODEL_INDEX。")

    params = merge_model_params(models_cfg, None if is_custom else choice, overrides=overrides)

    model_url = custom_m_url if is_custom else params.get("model_url")
    mmproj_url = custom_mm_url if is_custom else params.get("mmproj_url")
    draft_url = None if is_custom else params.get("draft_url")

    _print_flush(f"=== 选中模型: {choice} | 连接方式: {tunnel_mode} ===")
    cleanup_processes()

    models_dir = resolve_models_dir(runtime_cfg, use_google_drive=use_drive)
    assets = download_model_assets(
        model_url,
        mmproj_url,
        models_dir,
        log=_print_flush,
        draft_url=draft_url,
    )

    cmd = build_server_command(
        server_bin=Path(runtime_info["server_bin"]),
        model_path=assets["model_path"],
        mmproj_path=assets["mmproj_path"],
        params=params,
        host=default_host,
        port=port,
        draft_path=assets.get("draft_path"),
    )
    server_proc = start_llama_server(
        cmd=cmd,
        ld_library_path=str(runtime_info["ld_library_path"]),
        host=default_host,
        port=port,
        timeout=startup_timeout,
        log=_print_flush,
    )

    if tunnel_mode == "tailscale":
        ts_proc = start_tailscale_tunnel(
            port=port,
            authkey=ts_key_val,
            hostname=ts_hostname,
            log=_print_flush,
        )
        stream_tailscale_logs(ts_proc, server_proc)
    else:
        tunnel_proc = start_tunnel(
            port=port,
            tunnel_token=cf_token_val,
            custom_domain=domain_val,
            log=_print_flush,
        )
        stream_tunnel_logs(tunnel_proc, server_proc)
