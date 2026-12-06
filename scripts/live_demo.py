"""Serve the isolated-sign webcam demo on localhost."""

from __future__ import annotations

import argparse
import json
import secrets
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asl.config import REPO_ROOT, load_config  # noqa: E402
from asl.live_recognition import CAPTURE_FPS, CAPTURE_SIZE, LiveModels, LiveSession, inspect_hand_image  # noqa: E402


class DemoServer(ThreadingHTTPServer):
    def __init__(self, address, models):
        super().__init__(address, DemoHandler)
        self.models = models
        self.lock = Lock()
        self.session = None
        self.token = None

    def end_session(self):
        if self.session is not None:
            self.session.close()
        self.session = None
        self.token = None


class DemoHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    MAX_JPEG_BYTES = 512 * 1024
    STATIC = {"/": ("index.html", "text/html"), "/live.css": ("live.css", "text/css"),
              "/live.js": ("live.js", "text/javascript")}

    def log_request(self, code="-", size="-"):
        # The frame endpoint can receive up to 12 requests a second.
        if self.path != "/frame" or str(code) != "200":
            super().log_request(code, size)

    def send_body(self, status, data, content_type):
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status, data):
        self.send_body(status, json.dumps(data).encode("utf-8"), "application/json")

    def local_request(self):
        host = self.headers.get("Host", "")
        hostname = host.split(":", 1)[0]
        origin = self.headers.get("Origin")
        return hostname in {"127.0.0.1", "localhost"} and origin in {None, f"http://{host}"}

    def do_GET(self):
        if not self.local_request():
            self.send_json(403, {"error": "Open the demo using its localhost address."})
        elif self.path in self.STATIC:
            filename, media = self.STATIC[self.path]
            self.send_body(200, (REPO_ROOT / "web" / "live" / filename).read_bytes(), media)
        else:
            self.send_json(404, {"error": "Page not found."})

    def do_POST(self):
        try:
            if not self.local_request():
                self.close_connection = True
                self.send_json(403, {"error": "The demo accepts camera frames from localhost."})
                return
            if self.path == "/start":
                from mediapipe.python.solutions.hands import HAND_CONNECTIONS

                with self.server.lock:
                    self.server.end_session()
                    self.server.session = LiveSession(self.server.models)
                    self.server.token = secrets.token_urlsafe(24)
                    response = {"session": self.server.token, "fps": CAPTURE_FPS, "size": CAPTURE_SIZE,
                                "hand_connections": sorted(HAND_CONNECTIONS)}
            elif self.path == "/stop":
                with self.server.lock:
                    if self.server.token and self.headers.get("X-Camera-Session") == self.server.token:
                        self.server.end_session()
                response = {"state": "stopped"}
            elif self.path == "/frame":
                response = self.process_frame()
                if response is None:
                    self.send_json(409, {"error": "Camera session expired. Start the camera again."})
                    return
            elif self.path == "/inspect-image":
                frame = self.read_frame()
                with self.server.lock:
                    response = inspect_hand_image(frame)
            else:
                self.send_json(404, {"error": "Endpoint not found."})
                return
            self.send_json(200, response)
        except ValueError as exc:
            self.close_connection = True
            self.send_json(400, {"error": str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def read_frame(self):
        self.connection.settimeout(15)
        length = int(self.headers.get("Content-Length", "0"))
        if self.headers.get_content_type() != "image/jpeg" or not 0 < length <= self.MAX_JPEG_BYTES:
            raise ValueError("input must be a JPEG smaller than 512 KiB")
        payload = self.rfile.read(length)
        if len(payload) != length:
            raise ValueError("incomplete image")
        frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None or max(frame.shape[:2]) > CAPTURE_SIZE:
            raise ValueError(f"image must decode to at most {CAPTURE_SIZE} pixels on each side")
        return frame

    def process_frame(self):
        timestamp = float(self.headers.get("X-Frame-Time", "nan"))
        frame = self.read_frame()
        with self.server.lock:
            if self.server.token is None or self.headers.get("X-Camera-Session") != self.server.token:
                return None
            event, _ = self.server.session.push(frame, timestamp,
                                                include_hand_landmarks=self.headers.get("X-Hand-Debug") == "1")
            return event


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model-dir", type=Path, default=cfg["paths"]["models"] / "session7")
    parser.add_argument("--threads", type=int, default=cfg["torch_main"]["cpu_threads"])
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.threads < 1:
        parser.error("port must be between 1 and 65535 and threads must be positive")
    cv2.setNumThreads(1)
    models = LiveModels(cfg, args.model_dir, args.threads)
    with DemoServer((args.host, args.port), models) as server:
        print(f"ASL demo ready at http://127.0.0.1:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            with server.lock:
                server.end_session()


if __name__ == "__main__":
    main()
