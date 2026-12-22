"""Runtime environment setup and stable-diffusion.cpp binary management."""

import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional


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


def _extract_archive(archive_path: Path, target_dir: Path) -> None:
    """Extract .tar.gz/.tgz/.tar.bz2 or .zip archive into target_dir."""
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    name = archive_path.name.lower()
    if name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(path=target_dir)
    elif name.endswith(".tar.bz2"):
        with tarfile.open(archive_path, "r:bz2") as tar:
            tar.extractall(path=target_dir)
    elif name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(path=target_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path.name}")


def _ensure_component(url: str, component_name: str, runtime_dir: Path) -> Path:
    """Download and extract a runtime component archive (e.g. cudart) if missing or URL changed."""
    downloads_dir = runtime_dir / "downloads"
    downloads_dir.mkdir(parents=True, exist_ok=True)

    extract_dir = runtime_dir / component_name
    marker_file = extract_dir / ".source_url"

    if extract_dir.exists() and marker_file.exists():
        if marker_file.read_text(encoding="utf-8").strip() == url.strip():
            print(f"[runtime] {component_name} 已是最新配置，跳过下载。")
            return extract_dir

    filename = url.rstrip("/").split("/")[-1] or f"{component_name}.tar.gz"
    archive_path = downloads_dir / filename

    print(f"[runtime] 正在下载 {component_name}: {url}")
    if shutil.which("wget"):
        subprocess.run(["wget", "-q", "--show-progress", "-c", url, "-O", str(archive_path)], check=True)
    else:
        urllib.request.urlretrieve(url, archive_path)

    print(f"[runtime] 正在解压 {filename} -> {extract_dir}")
    _extract_archive(archive_path, extract_dir)
    marker_file.write_text(url.strip(), encoding="utf-8")
    return extract_dir


def find_library_dirs(root_dirs: List[Path]) -> List[Path]:
    """Recursively find all directories containing shared library (.so*) files."""
    lib_dirs = set()
    for root in root_dirs:
        if not root.exists():
            continue
        for path in root.rglob("*.so*"):
            if path.is_file() or path.is_symlink():
                lib_dirs.add(path.parent.resolve())
    return sorted(lib_dirs)


def setup_runtime(runtime_cfg: Optional[dict] = None, verify: bool = True) -> Dict[str, object]:
    """Ensure sd-server and CUDA 12 runtime libraries are installed and return runtime paths."""
    cfg = runtime_cfg or load_runtime_config()
    print_environment_info()
    nvidia_ld = register_nvidia_python_libs()

    runtime_dir = Path(cfg["storage"]["runtime_dir"])
    sd_cfg = cfg["sd_cpp"]
    server_url = sd_cfg["server_url"]
    cudart_url = str(sd_cfg.get("cudart_url") or "").strip()

    server_bin = _ensure_binary(server_url, "sd-server", runtime_dir)

    extra_lib_dirs: List[Path] = []
    if cudart_url:
        cudart_root = _ensure_component(cudart_url, "cudart", runtime_dir)
        extra_lib_dirs = find_library_dirs([cudart_root])
        print(f"[runtime] 已发现 {len(extra_lib_dirs)} 个 cudart 动态库目录。")

    ld_parts = [str(d) for d in extra_lib_dirs]
    if nvidia_ld:
        for part in nvidia_ld.split(":"):
            if part and part not in ld_parts:
                ld_parts.append(part)
    full_ld = ":".join(ld_parts)
    if full_ld:
        os.environ["LD_LIBRARY_PATH"] = full_ld

    if verify:
        env = os.environ.copy()
        if full_ld:
            env["LD_LIBRARY_PATH"] = full_ld
        res = subprocess.run([str(server_bin), "--help"], env=env, capture_output=True, text=True)
        combined = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        if res.returncode != 0 and "error while loading shared libraries" in combined:
            raise RuntimeError(f"sd-server 缺少动态库，请检查 cudart_url 配置:\n{combined}")
        head = combined.splitlines()[:2]
        print(f"[runtime] sd-server 就绪: {server_bin}")
        if head:
            print(f"[runtime] 自检输出: {' | '.join(h.strip() for h in head if h.strip())}")

    return {
        "server_bin": server_bin,
        "runtime_dir": runtime_dir,
        "lib_dirs": extra_lib_dirs,
        "ld_library_path": full_ld,
    }
