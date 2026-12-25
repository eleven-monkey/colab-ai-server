"""Multi-component model downloader (diffusion_model, llm, vae, tokenizer) with Drive cache."""

import os
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Dict, Optional

from .secrets_helper import get_hf_token

LogFn = Callable[[str], None]


def ensure_google_drive_mounted(mount_point: str = "/content/drive") -> bool:
    """Mount Google Drive in Colab if not already mounted."""
    if os.path.ismount(mount_point) or Path(mount_point, "MyDrive").exists():
        return True
    try:
        from google.colab import drive  # type: ignore

        drive.mount(mount_point)
        return True
    except Exception as exc:
        print(f"[storage] 挂载 Google Drive 失败（将回退到本地存储）: {exc}")
        return False


def resolve_models_dir(runtime_cfg: dict, use_google_drive: bool = False) -> Path:
    """Resolve and create the target directory for storing downloaded SD models."""
    storage = runtime_cfg.get("storage", {})
    local_dir = Path(storage.get("local_models_dir", "/content/models"))
    drive_dir = Path(storage.get("drive_models_dir", "/content/drive/MyDrive/ai-colab-cache/models"))

    if use_google_drive and ensure_google_drive_mounted():
        target = drive_dir
    else:
        target = local_dir

    target.mkdir(parents=True, exist_ok=True)
    return target


def _filename_from_url(url: str, fallback: str) -> str:
    parsed = urllib.parse.urlparse(url)
    name = urllib.parse.unquote(os.path.basename(parsed.path))
    return name if name else fallback


def _download_single(
    url: str,
    dest_dir: Path,
    filename: Optional[str] = None,
    hf_token: Optional[str] = None,
    log: LogFn = print,
) -> Path:
    """Download a single model asset with resume support and progress logging."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    final_name = (filename or "").strip() or _filename_from_url(url, fallback="model.bin")
    dest_path = dest_dir / final_name

    if dest_path.exists() and dest_path.stat().st_size > 0:
        log(f"[download] 已存在，检查/续传: {dest_path}")
    else:
        log(f"[download] 开始下载: {url}")
        log(f"[download] 保存路径: {dest_path}")

    if shutil.which("wget"):
        cmd = ["wget", "-c", "--progress=dot:giga"]
        if hf_token and "huggingface.co" in url:
            cmd.extend(["--header", f"Authorization: Bearer {hf_token}"])
        cmd.extend([url, "-O", str(dest_path)])
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        last_log = 0.0
        for line in iter(proc.stdout.readline, ""):
            text = line.strip()
            if not text:
                continue
            now = time.time()
            if "%" in text or "saved" in text.lower() or "error" in text.lower() or now - last_log >= 3.0:
                log(f"[wget] {text}")
                last_log = now
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"wget 下载失败 (exit={ret}): {url}")
    else:
        req = urllib.request.Request(url)
        if hf_token and "huggingface.co" in url:
            req.add_header("Authorization", f"Bearer {hf_token}")
        with urllib.request.urlopen(req) as resp, open(dest_path, "wb") as out:
            shutil.copyfileobj(resp, out)

    if not dest_path.exists() or dest_path.stat().st_size == 0:
        raise RuntimeError(f"下载失败或文件为空: {url}")

    size_mb = dest_path.stat().st_size / (1024 * 1024)
    log(f"[download] ✔ 完成: {dest_path.name} ({size_mb:.1f} MB)")
    return dest_path.resolve()


def download_sd_assets(
    params: dict,
    models_root: Path,
    log: LogFn = print,
) -> Dict[str, Optional[Path]]:
    """Download diffusion model, text encoder (llm), VAE, and optional tokenizer."""
    hf_token = get_hf_token()
    components = [
        ("diffusion_model", "diffusion_models", "diffusion_model_url", "diffusion_model_filename", True),
        ("llm", "text_encoders", "llm_url", "llm_filename", False),
        ("llm_vision", "text_encoders", "llm_vision_url", "llm_vision_filename", False),
        ("vae", "vae", "vae_url", "vae_filename", False),
        ("tokenizer", "tokenizers", "tokenizer_url", "tokenizer_filename", False),
    ]

    result: Dict[str, Optional[Path]] = {}
    for key, subdir, url_key, name_key, required in components:
        url = str(params.get(url_key) or "").strip()
        if not url:
            if required:
                raise ValueError(f"{url_key} 不能为空。")
            result[f"{key}_path"] = None
            continue
        custom_name = str(params.get(name_key) or "").strip() or None
        result[f"{key}_path"] = _download_single(
            url=url,
            dest_dir=models_root / subdir,
            filename=custom_name,
            hf_token=hf_token,
            log=log,
        )

    return result
