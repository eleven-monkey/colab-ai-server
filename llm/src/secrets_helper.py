"""Helpers for reading secrets safely from Colab userdata or environment variables."""

import os
from typing import Optional


def get_secret(name: str, default: Optional[str] = None) -> Optional[str]:
    """Read a secret from Google Colab userdata first, then environment variables."""
    try:
        from google.colab import userdata  # type: ignore

        val = userdata.get(name)
        if val is not None and str(val).strip():
            return str(val).strip()
    except Exception:
        pass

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
