"""Interactive ipywidgets launcher UI for Google Colab with real-time logging."""

import threading
from collections import deque
from pathlib import Path
from typing import Dict, Optional

import ipywidgets as widgets
from IPython.display import display

from .downloader import download_model_assets, resolve_models_dir
from .runtime import load_runtime_config, setup_runtime
from .secrets_helper import get_cloudflare_config
from .server import build_server_command, cleanup_processes, load_models_config, merge_model_params, start_llama_server
from .tunnel import TRYCLOUDFLARE_RE, start_tunnel

CUSTOM_OPTION = "自定义 URL (Custom)"
MAX_LOG_LINES = 250


def render_launcher_ui(runtime_info: Optional[Dict[str, object]] = None) -> None:
    """Render an interactive ipywidgets panel with live log streaming."""
    runtime_cfg = load_runtime_config()
    models_cfg = load_models_config()
    if runtime_info is None:
        runtime_info = setup_runtime(runtime_cfg, verify=True)

    models_dict = models_cfg.get("models", {})
    model_names = list(models_dict.keys()) + [CUSTOM_OPTION]
    default_port = int(runtime_cfg.get("server", {}).get("port", 8188))
    default_host = runtime_cfg.get("server", {}).get("host", "127.0.0.1")
    startup_timeout = int(runtime_cfg.get("server", {}).get("startup_timeout", 180))

    secret_cf = get_cloudflare_config()
    has_secret_token = bool(secret_cf.get("tunnel_token"))

    state = {"server_proc": None, "tunnel_proc": None}
    log_lock = threading.Lock()
    log_lines: deque = deque(maxlen=MAX_LOG_LINES)

    # --- Widgets ---
    model_dropdown = widgets.Dropdown(
        options=model_names,
        value=model_names[0],
        description="选择模型:",
        layout=widgets.Layout(width="95%"),
    )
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
    moe_input = widgets.Text(value="", placeholder="留空表示不启用", description="CPU MoE:", layout=widgets.Layout(width="240px"))
    port_input = widgets.IntText(value=default_port, description="端口:", layout=widgets.Layout(width="200px"))
    drive_checkbox = widgets.Checkbox(value=False, description="使用 Google Drive 缓存模型")

    cf_status = (
        "<span style='color:green'>已从 Colab Secrets 读取 CF_TUNNEL_TOKEN</span>"
        if has_secret_token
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

    start_btn = widgets.Button(description="下载并启动服务", button_style="success", icon="play")
    stop_btn = widgets.Button(description="停止服务", button_style="danger", icon="stop", disabled=True)
    status_banner = widgets.HTML(value="<b>状态:</b> 空闲，等待启动。")
    log_box = widgets.Textarea(
        value="",
        placeholder="点击「下载并启动服务」后，此处将实时显示下载、模型加载与隧道日志...",
        disabled=True,
        layout=widgets.Layout(width="98%", height="340px"),
    )

    def _log(msg: str) -> None:
        with log_lock:
            log_lines.append(msg)
            log_box.value = "\n".join(log_lines)

    def _set_status(html_text: str) -> None:
        status_banner.value = f"<b>状态:</b> {html_text}"

    def _sync_fields_from_selection(*_args) -> None:
        choice = model_dropdown.value
        is_custom = choice == CUSTOM_OPTION
        custom_box.layout.display = "flex" if is_custom else "none"

        params = merge_model_params(models_cfg, None if is_custom else choice)
        ctx_input.value = int(params.get("ctx_size") or 32768)
        moe_val = params.get("n_cpu_moe")
        moe_input.value = "" if moe_val is None else str(moe_val)

        if is_custom:
            desc_html.value = "<i>自定义模式：请在下方填写 GGUF 下载地址。</i>"
        else:
            desc = models_dict[choice].get("description", "")
            has_mmproj = "是" if models_dict[choice].get("mmproj_url") else "否"
            desc_html.value = f"<b>说明:</b> {desc} &nbsp;|&nbsp; <b>多模态 (mmproj):</b> {has_mmproj}"

    model_dropdown.observe(_sync_fields_from_selection, names="value")
    _sync_fields_from_selection()

    def _stop_running() -> None:
        for key in ("tunnel_proc", "server_proc"):
            proc = state.get(key)
            if proc is not None and proc.poll() is None:
                proc.terminate()
            state[key] = None
        cleanup_processes()
        stop_btn.disabled = True
        start_btn.disabled = False

    def _on_stop_clicked(_btn) -> None:
        _log("[ui] 正在停止服务...")
        _stop_running()
        _set_status("已停止。")
        _log("[ui] 服务已停止。")

    def _on_start_clicked(_btn) -> None:
        start_btn.disabled = True
        stop_btn.disabled = False
        with log_lock:
            log_lines.clear()
            log_box.value = ""
        _set_status("<span style='color:#0b66c3'>正在准备下载与启动...</span>")

        def _worker() -> None:
            try:
                _stop_running()
                start_btn.disabled = True
                stop_btn.disabled = False

                choice = model_dropdown.value
                is_custom = choice == CUSTOM_OPTION

                moe_raw = moe_input.value.strip()
                overrides = {
                    "ctx_size": int(ctx_input.value),
                    "n_cpu_moe": int(moe_raw) if moe_raw else None,
                }
                params = merge_model_params(models_cfg, None if is_custom else choice, overrides=overrides)

                model_url = custom_model_url.value.strip() if is_custom else params.get("model_url")
                mmproj_url = custom_mmproj_url.value.strip() if is_custom else params.get("mmproj_url")

                _set_status("<span style='color:#0b66c3'>正在下载模型文件...</span>")
                models_dir = resolve_models_dir(runtime_cfg, use_google_drive=drive_checkbox.value)
                assets = download_model_assets(model_url, mmproj_url, models_dir, log=_log)

                _set_status("<span style='color:#0b66c3'>正在加载模型到显存并启动 llama-server...</span>")
                port = int(port_input.value)
                cmd = build_server_command(
                    server_bin=Path(runtime_info["server_bin"]),
                    model_path=assets["model_path"],
                    mmproj_path=assets["mmproj_path"],
                    params=params,
                    host=default_host,
                    port=port,
                )
                server_proc = start_llama_server(
                    cmd=cmd,
                    ld_library_path=str(runtime_info["ld_library_path"]),
                    host=default_host,
                    port=port,
                    timeout=startup_timeout,
                    log=_log,
                )
                state["server_proc"] = server_proc

                _set_status("<span style='color:#0b66c3'>正在启动 Cloudflare 隧道...</span>")
                token_val = cf_token_override.value.strip() or None
                domain_val = cf_domain_override.value.strip() or None
                tunnel_proc = start_tunnel(port=port, tunnel_token=token_val, custom_domain=domain_val, log=_log)
                state["tunnel_proc"] = tunnel_proc

                if domain_val and (token_val or has_secret_token):
                    base = domain_val.rstrip("/")
                    _set_status(f"<span style='color:green'>✅ 运行中</span> — OpenAI 接口: <code>{base}/v1</code>")
                elif token_val or has_secret_token:
                    _set_status("<span style='color:green'>✅ 运行中</span>（专属隧道已连接）")

                assert tunnel_proc.stdout is not None
                for line in iter(tunnel_proc.stdout.readline, ""):
                    text = line.strip()
                    if not text:
                        continue
                    match = TRYCLOUDFLARE_RE.search(text)
                    if match:
                        url = match.group(0)
                        _set_status(f"<span style='color:green'>✅ 运行中</span> — 临时接口: <code>{url}/v1</code>")
                        _log("=" * 60)
                        _log(f"临时公网地址: {url}")
                        _log(f"OpenAI 兼容接口: {url}/v1")
                        _log("=" * 60)
                    _log(f"[tunnel] {text}")
            except Exception as exc:
                _log(f"\n❌ 启动失败: {exc}")
                _set_status(f"<span style='color:red'>❌ 启动失败: {exc}</span>")
                _stop_running()

        threading.Thread(target=_worker, daemon=True).start()

    start_btn.on_click(_on_start_clicked)
    stop_btn.on_click(_on_stop_clicked)

    panel = widgets.VBox(
        [
            widgets.HTML("<h3>llama.cpp Colab API 启动台</h3>"),
            model_dropdown,
            desc_html,
            custom_box,
            widgets.HBox([ctx_input, moe_input, port_input]),
            drive_checkbox,
            cf_hint,
            cf_token_override,
            cf_domain_override,
            widgets.HBox([start_btn, stop_btn]),
            status_banner,
            log_box,
        ]
    )
    display(panel)
