"""Helpers for reading secrets safely from Colab userdata or environment variables."""

import os
from typing import Optional


def get_secret(name: str, default: Optional[str] = None) -> Optional[str]:
    """Read a secret from Google Colab userdata first, then environment variables."""
    try:
        from google.colab import userdata  # type: ignore
    except ImportError:
        userdata = None

    if userdata is not None:
        try:
            val = userdata.get(name)
            if val is not None and str(val).strip():
                return str(val).strip()
        except Exception as exc:
            exc_name = type(exc).__name__
            if "NotebookAccessError" in exc_name:
                print(
                    f"[secrets] ⚠️ 密钥 '{name}' 未开启当前笔记本的访问权限："
                    "请在 Colab 左侧「🔑 Secrets」面板中打开该密钥右侧的开关，然后重新运行。",
                    flush=True,
                )
            elif "SecretNotFoundError" in exc_name:
                print(f"[secrets] 提示: Colab Secrets 中未找到 '{name}'。", flush=True)
            elif exc_name == "AttributeError" and "kernel" in str(exc):
                # Non-Colab environments (e.g. Kaggle) may have google.colab installed without an active Colab kernel.
                pass
            else:
                print(f"[secrets] 读取 Colab Secret '{name}' 失败 ({exc_name}): {exc}", flush=True)

    env_val = os.environ.get(name)
    if env_val is not None and env_val.strip():
        return env_val.strip()
    return default


def get_cloudflare_config() -> dict:
    """Return Cloudflare tunnel token and optional custom domain from secrets."""
    return {
        "tunnel_token": get_secret("CF_TUNNEL_TOKEN", ""),
        "custom_domain": get_secret("CF_CUSTOM_DOMAIN", ""),
    }


def get_hf_token() -> Optional[str]:
    """Return optional HuggingFace token from secrets."""
    return get_secret("HF_TOKEN")


def get_tailscale_authkey() -> Optional[str]:
    """Return optional Tailscale auth key (TS_AUTHKEY) from secrets."""
    return get_secret("TS_AUTHKEY")
