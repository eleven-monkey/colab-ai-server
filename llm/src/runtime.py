"""Runtime environment setup and dynamic llama.cpp binary discovery."""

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


def _extract_archive(archive_path: Path, target_dir: Path) -> None:
    """Extract .tar.gz/.tgz or .zip archive into target_dir."""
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
    """Download and extract a runtime component if missing or if its URL changed."""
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


def find_executable(root_dir: Path, names: List[str]) -> Optional[Path]:
    """Recursively locate an executable file matching any candidate name."""
    for path in root_dir.rglob("*"):
        if path.is_file() and path.name in names:
            try:
                path.chmod(path.stat().st_mode | 0o755)
            except OSError:
                pass
            return path
    return None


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
    """Ensure llama.cpp and cudart are installed and return dynamically discovered paths."""
    cfg = runtime_cfg or load_runtime_config()
    print_environment_info()

    runtime_dir = Path(cfg["storage"]["runtime_dir"])
    llama_url = cfg["llama_cpp"]["llama_url"]
    cudart_url = cfg["llama_cpp"].get("cudart_url", "")

    llama_root = _ensure_component(llama_url, "llama", runtime_dir)
    lib_roots = [llama_root]
    if cudart_url and cudart_url.strip():
        cudart_root = _ensure_component(cudart_url, "cudart", runtime_dir)
        lib_roots.append(cudart_root)

    server_bin = find_executable(llama_root, ["llama-server", "llama-server.exe"])
    cli_bin = find_executable(llama_root, ["llama-cli", "llama-cli.exe"])
    if not server_bin:
        raise FileNotFoundError(f"在 {llama_root} 中未找到 llama-server 可执行文件，请检查压缩包内容。")

    lib_dirs = find_library_dirs(lib_roots)
    ld_library_path = ":".join(str(d) for d in lib_dirs)
    existing_ld = os.environ.get("LD_LIBRARY_PATH", "")
    full_ld = f"{ld_library_path}:{existing_ld}" if existing_ld else ld_library_path
    os.environ["LD_LIBRARY_PATH"] = full_ld

    if verify:
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = full_ld
        res = subprocess.run([str(server_bin), "--version"], env=env, capture_output=True, text=True)
        version_line = (res.stdout or res.stderr).strip().splitlines()[:2]
        print(f"[runtime] llama-server 就绪: {server_bin}")
        if version_line:
            print(f"[runtime] 版本信息: {' | '.join(version_line)}")

    return {
        "llama_root": llama_root,
        "server_bin": server_bin,
        "cli_bin": cli_bin,
        "lib_dirs": lib_dirs,
        "ld_library_path": full_ld,
    }
