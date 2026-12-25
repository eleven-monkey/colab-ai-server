"""FastAPI relay gateway with keepalive heartbeat, async /tasks polling, and CORS.

Features:
- POST /tasks & GET /tasks/{task_id}: Async job submission and polling (avoids Cloudflare 100s/524 timeout)
  with real-time denoising step parsing from sd_server.log.
- GET /tasks/{task_id}/events: SSE stream with periodic heartbeat comments and step progress updates.
- POST /v1/images/generations: OpenAI-compatible endpoint with leading-whitespace JSON heartbeat
  so Cloudflare Tunnel stays alive during long generations without breaking JSON clients.
- GET /health: Server status & model defaults for the local web client.
"""

import argparse
import asyncio
import base64
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

LogFn = Callable[[str], None]
MAX_REF_IMAGES = 10

# Matches typical stable-diffusion.cpp step progress lines, e.g.:
#   "| 3/8 - 1.25s/it" or "step 3/8" or "3/8 ["
STEP_RE = re.compile(r"(?:^|[\s|\[])(\d{1,3})\s*/\s*(\d{1,3})(?=\s*(?:-|\||\]|it|s/it|$))", re.MULTILINE)


def _round_to_multiple(value: int, multiple: int) -> int:
    if multiple <= 1:
        return max(64, int(value))
    return max(multiple, (int(value) // multiple) * multiple)


def _parse_latest_step(log_path: Path, start_offset: int) -> Optional[tuple]:
    """Read new bytes from sd_server.log since task start and extract the latest (step, total)."""
    if not log_path.exists():
        return None
    try:
        with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
            f.seek(max(0, start_offset))
            chunk = f.read()
    except OSError:
        return None
    if not chunk:
        return None
    matches = STEP_RE.findall(chunk)
    if not matches:
        return None
    for cur_s, tot_s in reversed(matches):
        cur, tot = int(cur_s), int(tot_s)
        if 0 < tot <= 500 and 0 <= cur <= tot:
            return cur, tot
    return None


def _build_sd_payload(req_data: Dict[str, Any]) -> Dict[str, Any]:
    """Convert normalized request dict to sd-server /v1/images/generations JSON body."""
    if "size" in req_data and isinstance(req_data["size"], str) and "x" in req_data["size"]:
        size_str = req_data["size"]
    else:
        mult = int(req_data.get("size_multiple") or 16)
        w = _round_to_multiple(int(req_data.get("width", 1024)), mult)
        h = _round_to_multiple(int(req_data.get("height", 1024)), mult)
        size_str = f"{w}x{h}"

    body: Dict[str, Any] = {
        "prompt": req_data["prompt"],
        "negative_prompt": req_data.get("negative_prompt", ""),
        "n": int(req_data.get("n", 1)),
        "size": size_str,
        "steps": int(req_data.get("steps", 8)),
        "cfg_scale": float(req_data.get("cfg_scale", 1.0)),
        "seed": int(req_data.get("seed", -1)),
        "response_format": req_data.get("response_format", "b64_json"),
    }
    if req_data.get("sampling_method"):
        body["sampling_method"] = req_data["sampling_method"]
    return body


def _call_sd_server(
    backend_url: str,
    payload: Dict[str, Any],
    timeout: int = 1800,
) -> Dict[str, Any]:
    """Send synchronous HTTP POST to local sd-server /v1/images/generations."""
    req = urllib.request.Request(
        f"{backend_url.rstrip('/')}/v1/images/generations",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"sd-server HTTP {exc.code}: {detail}") from exc


def _decode_image_input(raw_img: str, idx: int) -> Tuple[bytes, str, str]:
    """Decode a data URL or raw base64 string into (bytes, filename, mime_type)."""
    text = (raw_img or "").strip()
    mime = "image/png"
    ext = "png"
    if text.startswith("data:") and "," in text:
        header, b64_part = text.split(",", 1)
        m = re.match(r"data:([^;]+)", header)
        if m:
            mime = m.group(1).strip().lower()
            if "jpeg" in mime or "jpg" in mime:
                ext = "jpg"
            elif "webp" in mime:
                ext = "webp"
    else:
        b64_part = text
    data = base64.b64decode(b64_part)
    return data, f"ref_{idx + 1}.{ext}", mime


def _encode_multipart_form(
    fields: List[Tuple[str, str]],
    files: List[Tuple[str, str, str, bytes]],
) -> Tuple[bytes, str]:
    """Encode multipart/form-data body using only Python stdlib."""
    boundary = f"----sdcpp-{uuid.uuid4().hex}"
    chunks: List[bytes] = []
    for name, value in fields:
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n"
            ).encode("utf-8")
        )
    for field_name, filename, content_type, data in files:
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
                f"Content-Type: {content_type}\r\n\r\n"
            ).encode("utf-8")
        )
        chunks.append(data)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _build_sd_edit_multipart(req_data: Dict[str, Any]) -> Tuple[bytes, str, int]:
    """Build multipart/form-data payload for sd-server POST /v1/images/edits."""
    images = req_data.get("images") or []
    if not isinstance(images, list) or len(images) == 0:
        raise ValueError("请至少提供 1 张参考图 (images)。")
    if len(images) > MAX_REF_IMAGES:
        raise ValueError(f"最多支持 {MAX_REF_IMAGES} 张参考图，当前收到 {len(images)} 张。")

    mult = int(req_data.get("size_multiple") or 16)
    size_str = ""
    if "size" in req_data and isinstance(req_data["size"], str) and "x" in req_data["size"]:
        size_str = req_data["size"]
    elif req_data.get("width") and req_data.get("height"):
        w = _round_to_multiple(int(req_data["width"]), mult)
        h = _round_to_multiple(int(req_data["height"]), mult)
        size_str = f"{w}x{h}"

    steps = int(req_data.get("steps", 8))
    cfg_scale = float(req_data.get("cfg_scale", 1.0))
    seed = int(req_data.get("seed", -1))
    negative_prompt = str(req_data.get("negative_prompt") or "")

    extra_args: Dict[str, Any] = {
        "sample_steps": steps,
        "cfg_scale": cfg_scale,
        "seed": seed,
    }
    if negative_prompt:
        extra_args["negative_prompt"] = negative_prompt
    if req_data.get("sampling_method"):
        extra_args["sampling_method"] = req_data["sampling_method"]

    # sd-server reads prompt + sd_cpp_extra_args (or top-level JSON prompt trailer) + image[]
    fields: List[Tuple[str, str]] = [
        ("prompt", str(req_data.get("prompt") or "")),
        ("n", str(int(req_data.get("n", 1)))),
        ("output_format", "png"),
        ("response_format", "b64_json"),
        ("sd_cpp_extra_args", json.dumps(extra_args, ensure_ascii=False)),
    ]
    if size_str:
        fields.append(("size", size_str))

    files: List[Tuple[str, str, str, bytes]] = []
    for idx, raw_img in enumerate(images):
        img_bytes, filename, mime = _decode_image_input(str(raw_img), idx)
        files.append(("image[]", filename, mime, img_bytes))

    body_bytes, content_type = _encode_multipart_form(fields, files)
    return body_bytes, content_type, steps


def _call_sd_edits(
    backend_url: str,
    body_bytes: bytes,
    content_type: str,
    timeout: int = 1800,
) -> Dict[str, Any]:
    """Send multipart/form-data HTTP POST to local sd-server /v1/images/edits."""
    req = urllib.request.Request(
        f"{backend_url.rstrip('/')}/v1/images/edits",
        data=body_bytes,
        headers={"Content-Type": content_type},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"sd-server HTTP {exc.code}: {detail}") from exc


def create_app(
    backend_host: str = "127.0.0.1",
    backend_port: int = 1234,
    sd_log_path: str = "sd_server.log",
    generation_timeout: int = 1800,
    heartbeat_interval: int = 10,
    model_name: str = "",
    defaults: Optional[Dict[str, Any]] = None,
):
    """Create the FastAPI relay gateway application."""
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel

    class GenerateRequest(BaseModel):
        prompt: str
        negative_prompt: str = ""
        width: int = 1024
        height: int = 1024
        steps: int = 8
        cfg_scale: float = 1.0
        seed: int = -1
        sampling_method: Optional[str] = None
        size_multiple: int = 16

    class EditRequest(BaseModel):
        prompt: str
        images: List[str]
        negative_prompt: str = ""
        width: Optional[int] = 1024
        height: Optional[int] = 1024
        steps: int = 8
        cfg_scale: float = 1.0
        seed: int = -1
        sampling_method: Optional[str] = None
        size_multiple: int = 16

    backend_url = f"http://{backend_host}:{backend_port}"
    log_path = Path(sd_log_path)
    tasks: Dict[str, Dict[str, Any]] = {}
    tasks_lock = threading.Lock()
    gen_lock = threading.Lock()  # sd-server runs one image generation at a time safely

    app = FastAPI(title="SD.cpp Keepalive Relay Gateway")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _run_callable_task(task_id: str, total_steps: int, fn: Callable[[], Dict[str, Any]]) -> None:
        log_offset = log_path.stat().st_size if log_path.exists() else 0
        with tasks_lock:
            tasks[task_id]["log_offset"] = log_offset
            tasks[task_id]["message"] = "等待 GPU 队列..."

        with gen_lock:
            started_at = time.time()
            log_offset = log_path.stat().st_size if log_path.exists() else 0
            with tasks_lock:
                tasks[task_id].update(
                    {
                        "status": "processing",
                        "log_offset": log_offset,
                        "started_at": started_at,
                        "message": "正在生成图片...",
                    }
                )
            try:
                data = fn()
                b64_img = data["data"][0]["b64_json"]
                elapsed = round(time.time() - started_at, 2)
                with tasks_lock:
                    tasks[task_id].update(
                        {
                            "status": "completed",
                            "result": b64_img,
                            "step": total_steps,
                            "total_steps": total_steps,
                            "progress": 100.0,
                            "elapsed_seconds": elapsed,
                            "message": f"完成（耗时 {elapsed}s）",
                        }
                    )
            except Exception as exc:
                elapsed = round(time.time() - started_at, 2)
                with tasks_lock:
                    tasks[task_id].update(
                        {
                            "status": "failed",
                            "error": str(exc),
                            "elapsed_seconds": elapsed,
                            "message": f"失败: {exc}",
                        }
                    )

    def _run_task(task_id: str, payload: Dict[str, Any]) -> None:
        _run_callable_task(
            task_id,
            int(payload.get("steps", 8)),
            lambda: _call_sd_server(backend_url, payload, timeout=generation_timeout),
        )

    def _snapshot_task(task_id: str) -> Dict[str, Any]:
        with tasks_lock:
            task = tasks.get(task_id)
            if not task:
                raise HTTPException(status_code=404, detail="Task not found")
            snap = dict(task)

        if snap["status"] == "processing":
            parsed = _parse_latest_step(log_path, int(snap.get("log_offset", 0)))
            if parsed:
                cur, tot = parsed
                snap["step"] = cur
                snap["total_steps"] = tot
                snap["progress"] = round(min(99.0, (cur / max(1, tot)) * 100.0), 1)
                snap["message"] = f"降噪中: {cur}/{tot}"
            started = snap.get("started_at")
            if started:
                snap["elapsed_seconds"] = round(time.time() - started, 1)

        snap.pop("log_offset", None)
        snap.pop("started_at", None)
        return snap

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "backend": backend_url,
            "model": model_name,
            "heartbeat_interval": heartbeat_interval,
            "supports_edit": True,
            "max_ref_images": MAX_REF_IMAGES,
            "defaults": defaults or {},
            "active_tasks": sum(1 for t in tasks.values() if t.get("status") in ("queued", "processing")),
        }

    @app.post("/tasks")
    def create_task(req: GenerateRequest) -> Dict[str, Any]:
        task_id = str(uuid.uuid4())
        payload = _build_sd_payload(req.model_dump())
        with tasks_lock:
            tasks[task_id] = {
                "task_id": task_id,
                "status": "queued",
                "step": 0,
                "total_steps": payload["steps"],
                "progress": 0.0,
                "elapsed_seconds": 0.0,
                "message": "任务已提交，等待处理...",
                "created_at": time.time(),
            }
        thread = threading.Thread(target=_run_task, args=(task_id, payload), daemon=True)
        thread.start()
        return {"task_id": task_id, "status": "processing", "total_steps": payload["steps"]}

    @app.post("/tasks/edit")
    def create_edit_task(req: EditRequest) -> Dict[str, Any]:
        try:
            body_bytes, content_type, total_steps = _build_sd_edit_multipart(req.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        task_id = str(uuid.uuid4())
        with tasks_lock:
            tasks[task_id] = {
                "task_id": task_id,
                "status": "queued",
                "step": 0,
                "total_steps": total_steps,
                "progress": 0.0,
                "elapsed_seconds": 0.0,
                "message": f"编辑任务已提交（{len(req.images)} 张参考图），等待处理...",
                "created_at": time.time(),
            }
        thread = threading.Thread(
            target=_run_callable_task,
            args=(
                task_id,
                total_steps,
                lambda: _call_sd_edits(backend_url, body_bytes, content_type, timeout=generation_timeout),
            ),
            daemon=True,
        )
        thread.start()
        return {"task_id": task_id, "status": "processing", "total_steps": total_steps, "ref_count": len(req.images)}

    @app.get("/tasks/{task_id}")
    def get_task_status(task_id: str) -> Dict[str, Any]:
        return _snapshot_task(task_id)

    @app.get("/tasks/{task_id}/events")
    async def stream_task_events(task_id: str):
        # Validate task exists before opening SSE stream
        _snapshot_task(task_id)

        async def event_gen():
            last_heartbeat = time.time()
            while True:
                snap = _snapshot_task(task_id)
                light = {k: v for k, v in snap.items() if k != "result"}
                yield f"data: {json.dumps(light, ensure_ascii=False)}\n\n"
                if snap["status"] in ("completed", "failed"):
                    if snap["status"] == "completed":
                        yield f"event: done\ndata: {json.dumps({'task_id': task_id, 'status': 'completed'})}\n\n"
                    break
                if time.time() - last_heartbeat >= heartbeat_interval:
                    yield ": heartbeat\n\n"
                    last_heartbeat = time.time()
                await asyncio.sleep(2)

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/v1/images/generations")
    async def openai_images_generations(body: Dict[str, Any]):
        """OpenAI-compatible image generation endpoint with leading-whitespace heartbeat.

        Sends HTTP 200 immediately and emits a newline byte every `heartbeat_interval`
        seconds while sd-server generates, preventing Cloudflare 524 idle timeouts.
        """
        payload = _build_sd_payload(body)
        return _stream_keepalive_call(lambda: _call_sd_server(backend_url, payload, timeout=generation_timeout))

    @app.post("/v1/images/edits")
    async def openai_images_edits(body: Dict[str, Any]):
        """Image edit / multi-reference endpoint (JSON body with `images[]`) with keepalive heartbeat."""
        try:
            body_bytes, content_type, _ = _build_sd_edit_multipart(body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _stream_keepalive_call(
            lambda: _call_sd_edits(backend_url, body_bytes, content_type, timeout=generation_timeout)
        )

    def _stream_keepalive_call(fn: Callable[[], Dict[str, Any]]):
        result_box: Dict[str, Any] = {}
        done_event = threading.Event()

        def worker() -> None:
            try:
                with gen_lock:
                    result_box["data"] = fn()
            except Exception as exc:
                result_box["error"] = str(exc)
            finally:
                done_event.set()

        threading.Thread(target=worker, daemon=True).start()

        async def stream_json():
            yield b"\n"
            while not done_event.is_set():
                await asyncio.sleep(max(1, heartbeat_interval))
                if not done_event.is_set():
                    yield b"\n"
            if "error" in result_box:
                err_payload = {
                    "error": {
                        "message": result_box["error"],
                        "type": "server_error",
                    }
                }
                yield json.dumps(err_payload, ensure_ascii=False).encode("utf-8")
            else:
                yield json.dumps(result_box["data"], ensure_ascii=False).encode("utf-8")

        return StreamingResponse(
            stream_json(),
            media_type="application/json",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Keepalive-Mode": "leading-whitespace",
            },
        )

    return app


def start_gateway_process(
    listen_host: str = "127.0.0.1",
    listen_port: int = 8188,
    backend_host: str = "127.0.0.1",
    backend_port: int = 1234,
    sd_log_path: Path = Path("sd_server.log"),
    gateway_log_path: Path = Path("gateway.log"),
    generation_timeout: int = 1800,
    heartbeat_interval: int = 10,
    model_name: str = "",
    defaults: Optional[Dict[str, Any]] = None,
    log: LogFn = print,
) -> subprocess.Popen:
    """Start the relay gateway as a background subprocess and wait until its port is ready."""
    sd_dir = str(Path(__file__).resolve().parent.parent)
    cmd = [
        sys.executable,
        "-m",
        "src.gateway",
        "--listen-host", listen_host,
        "--listen-port", str(listen_port),
        "--backend-host", backend_host,
        "--backend-port", str(backend_port),
        "--sd-log", str(sd_log_path.resolve()),
        "--generation-timeout", str(generation_timeout),
        "--heartbeat-interval", str(heartbeat_interval),
        "--model-name", model_name or "",
        "--defaults-json", json.dumps(defaults or {}, ensure_ascii=False),
    ]

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{sd_dir}:{existing_pp}" if existing_pp else sd_dir

    if gateway_log_path.exists():
        gateway_log_path.unlink()
    log_fh = open(gateway_log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        cwd=sd_dir,
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    log(f"[gateway] 等待心跳中继网关监听 {listen_host}:{listen_port}...")
    ready = False
    for _ in range(30):
        time.sleep(1)
        if proc.poll() is not None:
            break
        try:
            with socket.create_connection((listen_host, listen_port), timeout=1):
                ready = True
                break
        except OSError:
            continue
    log_fh.close()

    if not ready:
        proc.terminate()
        tail = ""
        if gateway_log_path.exists():
            tail = gateway_log_path.read_text(encoding="utf-8", errors="ignore")[-2000:]
        raise RuntimeError(f"心跳中继网关未能启动。日志尾部:\n{tail}")

    log(f"[gateway] ✔ 心跳中继网关已就绪: http://{listen_host}:{listen_port} (heartbeat={heartbeat_interval}s)")
    return proc


def _main() -> None:
    parser = argparse.ArgumentParser(description="Run SD.cpp Keepalive Relay Gateway")
    parser.add_argument("--listen-host", default="127.0.0.1")
    parser.add_argument("--listen-port", type=int, default=8188)
    parser.add_argument("--backend-host", default="127.0.0.1")
    parser.add_argument("--backend-port", type=int, default=1234)
    parser.add_argument("--sd-log", default="sd_server.log")
    parser.add_argument("--generation-timeout", type=int, default=1800)
    parser.add_argument("--heartbeat-interval", type=int, default=10)
    parser.add_argument("--model-name", default="")
    parser.add_argument("--defaults-json", default="{}")
    args = parser.parse_args()

    import uvicorn

    defaults = json.loads(args.defaults_json) if args.defaults_json else {}
    app = create_app(
        backend_host=args.backend_host,
        backend_port=args.backend_port,
        sd_log_path=args.sd_log,
        generation_timeout=args.generation_timeout,
        heartbeat_interval=args.heartbeat_interval,
        model_name=args.model_name,
        defaults=defaults,
    )
    uvicorn.run(app, host=args.listen_host, port=args.listen_port)


if __name__ == "__main__":
    _main()
