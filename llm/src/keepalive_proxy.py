"""Lightweight SSE keepalive reverse proxy to prevent client TTFT/headers timeouts during long prefills."""

import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional


def start_keepalive_proxy(
    listen_host: str,
    listen_port: int,
    backend_host: str,
    backend_port: int,
    heartbeat_interval: float = 25.0,
) -> ThreadingHTTPServer:
    """Start a threaded HTTP proxy that sends empty OpenAI SSE chunks while waiting for upstream."""

    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _read_request_body(self) -> bytes:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                chunks = []
                while True:
                    size_line = self.rfile.readline().strip()
                    if not size_line:
                        break
                    chunk_size = int(size_line.split(b";", 1)[0], 16)
                    if chunk_size == 0:
                        while self.rfile.readline().strip():
                            pass
                        break
                    chunks.append(self.rfile.read(chunk_size))
                    self.rfile.read(2)  # trailing CRLF
                return b"".join(chunks)

            content_len = int(self.headers.get("Content-Length", "0") or "0")
            return self.rfile.read(content_len) if content_len > 0 else b""

        def _forward_request(self) -> None:
            body = self._read_request_body()

            is_stream = False
            req_model = "llama-cpp"
            if body and self.command == "POST":
                try:
                    parsed = json.loads(body.decode("utf-8"))
                    is_stream = bool(parsed.get("stream", False))
                    req_model = str(parsed.get("model") or "llama-cpp")
                except Exception:
                    is_stream = False

            print(f"[proxy] -> {self.command} {self.path} (bytes={len(body)}, stream={is_stream})", flush=True)

            fwd_headers = {
                k: v
                for k, v in self.headers.items()
                if k.lower() not in ("host", "content-length", "connection", "transfer-encoding", "accept-encoding")
            }
            fwd_headers["Accept-Encoding"] = "identity"
            if body:
                fwd_headers["Content-Length"] = str(len(body))

            conn = http.client.HTTPConnection(backend_host, backend_port, timeout=3600)
            try:
                conn.request(self.command, self.path, body=body if body else None, headers=fwd_headers)

                if not is_stream:
                    resp = conn.getresponse()
                    resp_body = resp.read()
                    self.send_response(resp.status, resp.reason)
                    for k, v in resp.getheaders():
                        if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                            self.send_header(k, v)
                    self.send_header("Content-Length", str(len(resp_body)))
                    self.end_headers()
                    self.wfile.write(resp_body)
                    self.wfile.flush()
                    return

                # Streaming SSE path: reply 200 OK immediately and emit keepalive comments during prefill
                self.send_response(200, "OK")
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.flush()

                resp_holder: dict = {"resp": None, "err": None}
                ready_event = threading.Event()

                def _wait_upstream() -> None:
                    try:
                        resp_holder["resp"] = conn.getresponse()
                    except Exception as exc:
                        resp_holder["err"] = exc
                    finally:
                        ready_event.set()

                threading.Thread(target=_wait_upstream, daemon=True).start()

                while not ready_event.wait(timeout=heartbeat_interval):
                    try:
                        chunk_obj = {
                            "id": "chatcmpl-keepalive",
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": req_model,
                            "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": None}],
                        }
                        payload = f"data: {json.dumps(chunk_obj, ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(payload)
                        self.wfile.flush()
                    except OSError:
                        return

                if resp_holder["err"] is not None:
                    err_payload = json.dumps({"error": {"message": str(resp_holder["err"])}})
                    self.wfile.write(f"data: {err_payload}\n\ndata: [DONE]\n\n".encode("utf-8"))
                    self.wfile.flush()
                    return

                resp = resp_holder["resp"]
                assert resp is not None
                if resp.status >= 400:
                    err_text = resp.read().decode("utf-8", errors="replace")
                    err_payload = json.dumps({"error": {"message": err_text, "code": resp.status}})
                    self.wfile.write(f"data: {err_payload}\n\ndata: [DONE]\n\n".encode("utf-8"))
                    self.wfile.flush()
                    return

                while True:
                    chunk = resp.read1(4096)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                conn.close()

        def do_GET(self) -> None:  # noqa: N802
            self._forward_request()

        def do_POST(self) -> None:  # noqa: N802
            self._forward_request()

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._forward_request()

    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((listen_host, listen_port), ProxyHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def stop_keepalive_proxy(server: Optional[ThreadingHTTPServer]) -> None:
    """Shutdown and close the keepalive proxy if running."""
    if server is not None:
        server.shutdown()
        server.server_close()
