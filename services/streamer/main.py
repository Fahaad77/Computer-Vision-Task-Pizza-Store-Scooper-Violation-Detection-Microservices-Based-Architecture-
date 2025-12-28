import asyncio
import base64
import json
import os
import threading
import time
from pathlib import Path

import pika
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse


CONFIG_PATH = os.environ.get("APP_CONFIG", "configs/app_config.json")
UPLOAD_DIR = Path("uploads")


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def connect_rabbitmq(retry_interval: float = 2.0):
    host = os.environ.get("RABBITMQ_HOST", "rabbitmq")
    params = pika.ConnectionParameters(host=host)
    while True:
        try:
            connection = pika.BlockingConnection(params)
            channel = connection.channel()
            return connection, channel
        except pika.exceptions.AMQPConnectionError:
            time.sleep(retry_interval)


class ResultCache:
    def __init__(self):
        self.lock = threading.Lock()
        self.last_frame = None
        self.last_count = 0
        self.last_violation = False
        self.last_frame_id = 0
        self.last_total_frames = 0
        self.last_video_fps = 0.0
        self.last_video_source = None
        self.last_payload = {}

    def update(self, payload):
        with self.lock:
            self.last_payload = payload
            self.last_violation = payload.get("violation", False)
            self.last_count = payload.get("violation_count", 0)
            self.last_frame_id = int(payload.get("frame_id", 0) or 0)
            self.last_total_frames = int(payload.get("total_frames", 0) or 0)
            self.last_video_fps = float(payload.get("video_fps", 0.0) or 0.0)
            self.last_video_source = payload.get("video_source")
            image_b64 = payload.get("image_b64")
            if image_b64:
                self.last_frame = base64.b64decode(image_b64)

    def snapshot(self):
        with self.lock:
            return (
                self.last_frame,
                self.last_count,
                self.last_violation,
                self.last_frame_id,
                self.last_total_frames,
                self.last_video_fps,
                self.last_video_source,
            )


cache = ResultCache()
app = FastAPI()


def consume_results():
    config = load_config()
    queue_results = config.get("queue_results", "results")
    while True:
        connection, channel = connect_rabbitmq()
        channel.queue_declare(queue=queue_results, durable=True)

        def callback(ch, method, properties, body):
            payload = json.loads(body.decode("utf-8"))
            cache.update(payload)
            ch.basic_ack(delivery_tag=method.delivery_tag)

        channel.basic_qos(prefetch_count=1)
        channel.basic_consume(queue=queue_results, on_message_callback=callback)
        try:
            channel.start_consuming()
        finally:
            connection.close()


def frame_generator():
    boundary = b"--frame"
    while True:
        frame = cache.snapshot()[0]
        if frame:
            yield boundary + b"\r\n"
            yield b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        else:
            time.sleep(0.1)


@app.on_event("startup")
async def startup_event():
    thread = threading.Thread(target=consume_results, daemon=True)
    thread.start()


@app.get("/")
async def index():
    html_path = Path("frontend/index.html")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/violations")
async def get_violations():
    (
        _,
        count,
        last_violation,
        frame_id,
        total_frames,
        video_fps,
        video_source,
    ) = cache.snapshot()
    return JSONResponse(
        {
            "count": count,
            "last_violation": last_violation,
            "frame_id": frame_id,
            "total_frames": total_frames,
            "video_fps": video_fps,
            "video_source": video_source,
        }
    )


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Only .mp4 files are supported.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename).name
    target_path = UPLOAD_DIR / f"{int(time.time())}_{safe_name}"

    with target_path.open("wb") as f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)

    config = load_config()
    config["video_source"] = str(target_path)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    return JSONResponse({"video_source": str(target_path)})


@app.get("/video.mjpg")
async def video_feed():
    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    while True:
        (
            _,
            count,
            last_violation,
            frame_id,
            total_frames,
            video_fps,
            video_source,
        ) = cache.snapshot()
        await ws.send_json(
            {
                "count": count,
                "last_violation": last_violation,
                "frame_id": frame_id,
                "total_frames": total_frames,
                "video_fps": video_fps,
                "video_source": video_source,
            }
        )
        await asyncio.sleep(0.5)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
