"""Runtime environment setup and stable-diffusion.cpp binary management."""

import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Dict, Optional


def load_runtime_config(config_path: Optional[Path] = None) -> dict:
    """Load runtime.json configuration."""
    if config_path is None:
        config_path = Path(__file__).resolve().parent.parent / "configs" / "runtime.json"
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def print_environment_info() -> None:
    """Print OS, Python, PyTorch, and CUDA availability."""
    print("=== Environment Configuration ===")
    print(f"OS: {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python: {sys.version.split()[0]}")
    try:
        import torch

        print(f"PyTorch: {torch.__version__} | CUDA Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA: {torch.version.cuda} | GPU: {torch.cuda.get_device_name(0)}")
        else:
            os.system("nvcc --version")
    except ImportError:
        print("PyTorch not installed; skipping torch CUDA check.")


def register_nvidia_python_libs() -> str:
    """Locate NVIDIA shared libraries bundled in Python dist/site-packages and register them."""
    lib_dirs = []
    patterns = [
        "/usr/local/lib/python*/dist-packages/nvidia/*/lib",
        "/usr/local/lib/python*/site-packages/nvidia/*/lib",
        "/opt/conda/lib/python*/site-packages/nvidia/*/lib",
    ]
    for pattern in patterns:
        for path in glob.glob(pattern):
            if os.path.isdir(path):
                lib_dirs.append(path)

    lib_dirs = sorted(set(lib_dirs))
    if lib_dirs:
        try:
            conf_path = Path("/etc/ld.so.conf.d/nvidia-python.conf")
            conf_path.write_text("\n".join(lib_dirs) + "\n", encoding="utf-8")
            subprocess.run(["ldconfig"], check=False, capture_output=True)
            print(f"[runtime] 已注册 {len(lib_dirs)} 个 NVIDIA Python lib 目录并刷新 ldconfig。")
        except OSError:
            pass

    existing_ld = os.environ.get("LD_LIBRARY_PATH", "")
    parts = [d for d in lib_dirs if d not in existing_ld.split(":")]
    if existing_ld:
        parts.append(existing_ld)
    full_ld = ":".join(p for p in parts if p)
    if full_ld:
        os.environ["LD_LIBRARY_PATH"] = full_ld
    return full_ld


def _ensure_binary(url: str, binary_name: str, runtime_dir: Path) -> Path:
    """Download a prebuilt binary if missing or if its source URL changed."""
    bin_dir = runtime_dir / "sd_cpp"
    bin_dir.mkdir(parents=True, exist_ok=True)
    target = bin_dir / binary_name
    marker = bin_dir / f".{binary_name}.source_url"

    if target.exists() and target.stat().st_size > 0 and marker.exists():
        if marker.read_text(encoding="utf-8").strip() == url.strip():
            os.chmod(target, target.stat().st_mode | 0o755)
            print(f"[runtime] {binary_name} 已是最新配置，跳过下载。")
            return target.resolve()

    print(f"[runtime] 正在下载 {binary_name}: {url}")
    if shutil.which("wget"):
        subprocess.run(["wget", "-q", "--show-progress", "-c", url, "-O", str(target)], check=True)
    else:
        urllib.request.urlretrieve(url, target)

    if not target.exists() or target.stat().st_size == 0:
        raise RuntimeError(f"下载 {binary_name} 失败或文件为空: {url}")

    os.chmod(target, target.stat().st_mode | 0o755)
    marker.write_text(url.strip(), encoding="utf-8")
    return target.resolve()


def setup_runtime(runtime_cfg: Optional[dict] = None, verify: bool = True) -> Dict[str, object]:
    """Ensure sd-server is installed, NVIDIA libs are registered, and return runtime paths."""
    cfg = runtime_cfg or load_runtime_config()
    print_environment_info()
    ld_library_path = register_nvidia_python_libs()

    runtime_dir = Path(cfg["storage"]["runtime_dir"])
    sd_cfg = cfg["sd_cpp"]
    server_url = sd_cfg["server_url"]

    server_bin = _ensure_binary(server_url, "sd-server", runtime_dir)

    if verify:
        env = os.environ.copy()
        if ld_library_path:
            env["LD_LIBRARY_PATH"] = ld_library_path
        res = subprocess.run([str(server_bin), "--help"], env=env, capture_output=True, text=True)
        head = ((res.stdout or "") + "\n" + (res.stderr or "")).strip().splitlines()[:2]
        print(f"[runtime] sd-server 就绪: {server_bin}")
        if head:
            print(f"[runtime] 自检输出: {' | '.join(h.strip() for h in head if h.strip())}")

    return {
        "server_bin": server_bin,
        "runtime_dir": runtime_dir,
        "ld_library_path": ld_library_path,
    }
