"""Model and multimodal projector (mmproj) downloader with optional Google Drive cache."""

import os
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, List, Optional, Union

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
    """Resolve and create the target directory for storing downloaded models."""
    storage = runtime_cfg.get("storage", {})
    local_dir = Path(storage.get("local_models_dir", "/content/models"))
    drive_dir = Path(storage.get("drive_models_dir", "/content/drive/MyDrive/ai-colab-cache/models"))

    if use_google_drive and ensure_google_drive_mounted():
        target = drive_dir
    else:
        target = local_dir

    target.mkdir(parents=True, exist_ok=True)
    return target


def _filename_from_url(url: str, fallback: str = "model.gguf") -> str:
    parsed = urllib.parse.urlparse(url)
    name = urllib.parse.unquote(os.path.basename(parsed.path))
    return name if name else fallback


def _download_single(
    url: str,
    dest_dir: Path,
    hf_token: Optional[str] = None,
    log: LogFn = print,
) -> Path:
    """Download a single file with resume support and periodic progress logging."""
    filename = _filename_from_url(url)
    dest_path = dest_dir / filename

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


def download_model_assets(
    model_url: Union[str, List[str]],
    mmproj_url: Optional[str],
    dest_dir: Path,
    log: LogFn = print,
    draft_url: Optional[str] = None,
) -> dict:
    """Download model GGUF (single or sharded list), optional mmproj, and optional draft model.

    Returns dict with 'model_path' (first shard if sharded), 'mmproj_path', and 'draft_path'.
    """
    hf_token = get_hf_token()
    urls = [model_url] if isinstance(model_url, str) else list(model_url)
    urls = [u.strip() for u in urls if u and u.strip()]
    if not urls:
        raise ValueError("model_url 不能为空。")

    downloaded_shards = [_download_single(u, dest_dir, hf_token=hf_token, log=log) for u in urls]
    mmproj_path = None
    if mmproj_url and mmproj_url.strip():
        mmproj_path = _download_single(mmproj_url.strip(), dest_dir, hf_token=hf_token, log=log)
    draft_path = None
    if draft_url and draft_url.strip():
        draft_path = _download_single(draft_url.strip(), dest_dir, hf_token=hf_token, log=log)

    return {
        "model_path": downloaded_shards[0],
        "mmproj_path": mmproj_path,
        "draft_path": draft_path,
    }
