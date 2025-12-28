import base64
import json
import os
import time
from pathlib import Path

import cv2
import pika


CONFIG_PATH = os.environ.get("APP_CONFIG", "configs/app_config.json")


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


def main():
    connection, channel = connect_rabbitmq()
    config = load_config()
    queue_frames = config.get("queue_frames", "frames")
    channel.queue_declare(queue=queue_frames, durable=True)

    cap = None
    current_source = None
    frame_id = 0
    total_frames = 0
    video_fps = 0.0

    try:
        while True:
            config = load_config()
            video_source = config.get("video_source")
            publish_fps = float(config.get("frame_publish_fps", 10))
            delay = 1.0 / publish_fps if publish_fps > 0 else 0.0

            if not video_source:
                time.sleep(1.0)
                continue

            if video_source != current_source:
                if cap is not None:
                    cap.release()
                    cap = None
                video_path = Path(video_source)
                if not video_path.exists():
                    time.sleep(1.0)
                    continue
                cap = cv2.VideoCapture(str(video_path))
                if not cap.isOpened():
                    cap.release()
                    cap = None
                    time.sleep(1.0)
                    continue
                current_source = video_source
                frame_id = 0
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
                video_fps = float(cap.get(cv2.CAP_PROP_FPS)) or publish_fps

            if cap is None:
                time.sleep(0.5)
                continue

            ok, frame = cap.read()
            if not ok:
                cap.release()
                cap = None
                continue

            ret, buf = cv2.imencode(".jpg", frame)
            if not ret:
                continue

            msg = {
                "frame_id": frame_id,
                "timestamp": time.time(),
                "image_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
                "total_frames": total_frames,
                "video_fps": video_fps,
                "video_source": current_source,
            }
            body = json.dumps(msg).encode("utf-8")

            try:
                channel.basic_publish(
                    exchange="",
                    routing_key=queue_frames,
                    body=body,
                    properties=pika.BasicProperties(delivery_mode=2),
                )
            except pika.exceptions.AMQPError:
                try:
                    connection.close()
                except pika.exceptions.AMQPError:
                    pass
                connection, channel = connect_rabbitmq()
                channel.queue_declare(queue=queue_frames, durable=True)
                continue

            frame_id += 1
            if delay:
                time.sleep(delay)
    finally:
        if cap is not None:
            cap.release()
        try:
            connection.close()
        except pika.exceptions.AMQPError:
            pass


if __name__ == "__main__":
    main()
