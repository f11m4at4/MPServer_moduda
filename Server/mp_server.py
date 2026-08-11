"""MediaPipe hand-motion capture server.

Captures one or more hands from a local camera, displays the annotated camera
feed by default, and broadcasts normalized hand landmark positions as JSON to
every connected WebSocket client.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
from pathlib import Path
import threading
import time
from urllib.request import urlretrieve
from collections.abc import Awaitable
from typing import Any

import cv2
import mediapipe as mp
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse

LOGGER = logging.getLogger("mp_server")
app = FastAPI(title="MediaPipe Hand Motion Server")
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"


class ConnectionManager:
    """Keeps track of clients receiving hand-motion frames."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._connections.add(websocket)

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._connections.discard(websocket)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        async with self._lock:
            connections = tuple(self._connections)
        if not connections:
            return

        message = json.dumps(payload, separators=(",", ":"))
        results = await asyncio.gather(
            *(connection.send_text(message) for connection in connections),
            return_exceptions=True,
        )
        for connection, result in zip(connections, results):
            if isinstance(result, Exception):
                LOGGER.info("Disconnecting unavailable WebSocket client: %s", result)
                await self.disconnect(connection)


clients = ConnectionManager()
latest_jpeg: bytes | None = None
frame_lock = threading.Lock()


@app.get("/", response_class=HTMLResponse)
async def monitor_page() -> str:
    """Serve a small browser-based live camera monitor."""
    return """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MediaPipe Hand Motion Monitor</title>
<style>body{margin:0;background:#111;color:#eee;font-family:system-ui,sans-serif}main{max-width:960px;margin:auto;padding:24px}img{display:block;width:100%;background:#000;border-radius:8px}#status{color:#7ee787}#gesture{font-size:2rem;color:#58a6ff}</style>
</head><body><main><h1>MediaPipe Hand Motion Monitor</h1><p id="status">Connecting to landmark stream...</p><p>인식 결과: <strong id="gesture">인식 중...</strong></p>
<img src="/video" alt="Live camera feed with hand landmarks"></main>
<script>const s=document.getElementById('status'),g=document.getElementById('gesture'),labels={'0':'신호 없음','1':'바위','2':'가위','3':'보'};const w=new WebSocket(`${location.protocol==='https:'?'wss':'ws'}://${location.host}/ws`);w.onopen=()=>s.textContent='Camera stream connected. Waiting for detected hands...';w.onmessage=e=>{const f=JSON.parse(e.data);g.textContent=labels[f.type]??'신호 없음';s.textContent=`Camera stream connected. Signal type: ${f.type}`};w.onclose=()=>s.textContent='Landmark stream disconnected.';</script>
</body></html>"""


def mjpeg_stream():
    """Yield the latest annotated camera frame as an MJPEG stream."""
    while True:
        with frame_lock:
            frame = latest_jpeg
        if frame:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        time.sleep(1 / 30)


@app.get("/video")
async def video_feed() -> StreamingResponse:
    return StreamingResponse(
        mjpeg_stream(), media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.websocket("/ws")
async def hand_motion_socket(websocket: WebSocket) -> None:
    """WebSocket endpoint. Frames are pushed as compact JSON text messages."""
    await clients.connect(websocket)
    try:
        while True:
            # Receive keeps the connection responsive to client close events.
            await websocket.receive()
    except WebSocketDisconnect:
        pass
    finally:
        await clients.disconnect(websocket)


def serialize_hands(results: Any) -> list[dict[str, Any]]:
    """Convert MediaPipe output to a JSON-friendly normalized coordinate format."""
    hands: list[dict[str, Any]] = []
    handedness = results.multi_handedness or []
    for index, landmarks in enumerate(results.multi_hand_landmarks or []):
        label = "Unknown"
        score = 0.0
        if index < len(handedness):
            classification = handedness[index].classification[0]
            label, score = classification.label, round(float(classification.score), 5)
        points = [
            {"id": landmark_id, "x": round(point.x, 6), "y": round(point.y, 6), "z": round(point.z, 6)}
            for landmark_id, point in enumerate(landmarks.landmark)
        ]
        hands.append({"handedness": label, "score": score, "gesture": classify_rps(points), "landmarks": points})
    return hands


def task_result_to_payload(result: Any) -> list[dict[str, Any]]:
    """Convert MediaPipe Tasks HandLandmarker output into the public format."""
    hands: list[dict[str, Any]] = []
    for landmarks, categories in zip(result.hand_landmarks, result.handedness):
        category = categories[0] if categories else None
        points = [
            {"id": landmark_id, "x": round(point.x, 6), "y": round(point.y, 6), "z": round(point.z, 6)}
            for landmark_id, point in enumerate(landmarks)
        ]
        hands.append({
            "handedness": category.category_name if category else "Unknown",
            "score": round(float(category.score), 5) if category else 0.0,
            "gesture": classify_rps(points),
            "landmarks": points,
        })
    return hands


def classify_rps(landmarks: list[dict[str, Any]]) -> str | None:
    """Recognize rock-paper-scissors from the four non-thumb finger states."""
    # Image y coordinates increase downward: a fingertip above its PIP joint
    # indicates an extended finger. Thumb is excluded because its pose depends
    # strongly on left/right handedness and camera angle.
    fingers = ((8, 6), (12, 10), (16, 14), (20, 18))
    extended = [landmarks[tip]["y"] < landmarks[pip]["y"] for tip, pip in fingers]

    if all(extended):
        return "보"
    if extended[:2] == [True, True] and not any(extended[2:]):
        return "가위"
    if not any(extended):
        return "바위"
    return None


def gesture_signal(hands: list[dict[str, Any]]) -> str:
    """Return the protocol signal: 0 none, 1 rock, 2 scissors, 3 paper."""
    signal_map = {"바위": "1", "가위": "2", "보": "3"}
    for hand in hands:
        signal = signal_map.get(hand["gesture"])
        if signal:
            return signal
    return "0"


def ensure_model(model_path: Path) -> Path:
    """Download the official HandLandmarker model once when using MediaPipe 1.x."""
    if not model_path.is_file():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        LOGGER.info("Downloading MediaPipe hand-landmarker model to %s", model_path)
        urlretrieve(MODEL_URL, model_path)
    return model_path


def draw_hands(frame: Any, hands: list[dict[str, Any]]) -> None:
    height, width = frame.shape[:2]
    for hand in hands:
        points = [(int(item["x"] * width), int(item["y"] * height)) for item in hand["landmarks"]]
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, points[start], points[end], (0, 255, 0), 2)
        for point in points:
            cv2.circle(frame, point, 4, (0, 0, 255), -1)


async def capture_loop(
    stop_event: threading.Event,
    camera_index: int,
    display: bool,
    max_hands: int,
    model_path: Path,
) -> None:
    global latest_jpeg
    # MSMF can open some Windows cameras but fail to deliver frames; DirectShow
    # is reliable for the locally connected camera used by this server.
    camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise RuntimeError(f"Unable to open camera index {camera_index}.")

    try:
        if hasattr(mp, "solutions"):
            # MediaPipe 0.10.x compatibility.
            hands_module = mp.solutions.hands
            detector_context = hands_module.Hands(
                static_image_mode=False, max_num_hands=max_hands, model_complexity=1,
                min_detection_confidence=0.5, min_tracking_confidence=0.5,
            )
            detect = lambda detector, image, _: (detector.process(image), False)
        else:
            # MediaPipe 1.x uses the Tasks API and a separately distributed model.
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            options = vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(ensure_model(model_path))),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_hands,
                min_hand_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            detector_context = vision.HandLandmarker.create_from_options(options)
            detect = lambda detector, image, timestamp_ms: (detector.detect_for_video(image, timestamp_ms), True)

        with detector_context as detector:
            while not stop_event.is_set():
                ok, frame = camera.read()
                if not ok:
                    LOGGER.warning("Camera frame could not be read; retrying.")
                    await asyncio.sleep(0.05)
                    continue

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                timestamp = time.time()
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame) if not hasattr(mp, "solutions") else rgb_frame
                results, is_tasks_api = detect(detector, image, int(timestamp * 1000))
                detected_hands = task_result_to_payload(results) if is_tasks_api else serialize_hands(results)
                # The WebSocket protocol deliberately uses only the requested
                # RPS signal: 0 none, 1 rock, 2 scissors, 3 paper.
                payload = {"type": gesture_signal(detected_hands)}
                await clients.broadcast(payload)

                annotated = frame.copy()
                draw_hands(annotated, detected_hands)
                encoded, jpeg = cv2.imencode(".jpg", annotated)
                if encoded:
                    with frame_lock:
                        latest_jpeg = jpeg.tobytes()

                if display:
                    cv2.imshow("MediaPipe Hand Motion (press q or Esc to stop)", annotated)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        stop_event.set()
                        break
                await asyncio.sleep(0)
    finally:
        camera.release()
        if display:
            cv2.destroyAllWindows()


async def run_server(args: argparse.Namespace) -> None:
    config = uvicorn.Config(app, host=args.host, port=args.port, log_level=args.log_level)
    server = uvicorn.Server(config)
    stop_event = threading.Event()
    server_task = asyncio.create_task(server.serve())
    try:
        await capture_loop(stop_event, args.camera, not args.no_display, args.max_hands, Path(args.model))
    finally:
        stop_event.set()
        server.should_exit = True
        with contextlib.suppress(asyncio.CancelledError):
            await server_task


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Broadcast MediaPipe hand landmarks over WebSocket.")
    parser.add_argument("--host", default="0.0.0.0", help="Interface for the FastAPI server (default: 0.0.0.0).")
    parser.add_argument("--port", type=int, default=8000, help="Server port (default: 8000).")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0).")
    parser.add_argument("--max-hands", type=int, default=2, choices=range(1, 5), metavar="1-4", help="Maximum hands to track.")
    parser.add_argument("--no-display", action="store_true", help="Disable the annotated camera window.")
    parser.add_argument("--model", default=str(Path(__file__).with_name("models") / "hand_landmarker.task"), help="MediaPipe 1.x model path; downloaded on first use.")
    parser.add_argument("--log-level", default="info", choices=("critical", "error", "warning", "info", "debug"))
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    asyncio.run(run_server(parse_args()))
