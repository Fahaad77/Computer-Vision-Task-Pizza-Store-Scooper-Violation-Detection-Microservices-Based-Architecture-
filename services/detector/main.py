import base64
import json
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pika
from ultralytics import YOLO


CONFIG_PATH = os.environ.get("APP_CONFIG", "configs/app_config.json")
DB_PATH = os.environ.get("VIOLATION_DB", "db/violations.db")
FRAME_SAVE_DIR = os.environ.get("VIOLATION_FRAMES", "db/violation_frames")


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


def ensure_db():
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS violations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp REAL,
            frame_id INTEGER,
            image_path TEXT,
            boxes_json TEXT
        )
        """
    )
    conn.commit()
    return conn


def point_in_roi(point: Tuple[float, float], roi: List[List[int]]) -> bool:
    poly = np.array(roi, dtype=np.int32)
    return cv2.pointPolygonTest(poly, point, False) >= 0


def bbox_iou(box_a, box_b) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    track_id: int
    centroid: Tuple[float, float]
    last_seen: int
    hand_in_roi: bool = False
    roi_enter_frame: int = -1
    scooper_recent_until: int = -1


class HandTracker:
    def __init__(self, distance_threshold: float = 80.0, max_age: int = 30):
        self.distance_threshold = distance_threshold
        self.max_age = max_age
        self.next_id = 1
        self.tracks: Dict[int, Track] = {}

    def update(self, centroids: List[Tuple[float, float]], frame_id: int) -> Dict[int, Tuple[float, float]]:
        assignments: Dict[int, Tuple[float, float]] = {}
        used_tracks = set()

        for centroid in centroids:
            best_id = None
            best_dist = None
            for track_id, track in self.tracks.items():
                if track_id in used_tracks:
                    continue
                dist = np.linalg.norm(np.array(track.centroid) - np.array(centroid))
                if dist <= self.distance_threshold and (best_dist is None or dist < best_dist):
                    best_dist = dist
                    best_id = track_id
            if best_id is None:
                track_id = self.next_id
                self.next_id += 1
                self.tracks[track_id] = Track(track_id=track_id, centroid=centroid, last_seen=frame_id)
                assignments[track_id] = centroid
                used_tracks.add(track_id)
            else:
                track = self.tracks[best_id]
                track.centroid = centroid
                track.last_seen = frame_id
                assignments[best_id] = centroid
                used_tracks.add(best_id)

        to_remove = [tid for tid, t in self.tracks.items() if frame_id - t.last_seen > self.max_age]
        for tid in to_remove:
            del self.tracks[tid]

        return assignments


class DetectorService:
    def __init__(self):
        self.config = load_config()
        self.roi = self.config.get("roi_polygon")
        if not self.roi:
            raise ValueError("roi_polygon is required in config")

        model_path = os.environ.get("YOLO_MODEL", "yolo12m-v2.pt")
        self.model = None
        self.names = {}
        # Some checkpoints reference custom blocks; add safe aliases when missing.
        try:
            from ultralytics.nn.modules import block as ultralytics_block
            from ultralytics.nn.modules.block import C2f

            if not hasattr(ultralytics_block, "A2C2f"):
                class A2C2f(C2f):
                    pass

                A2C2f.__module__ = ultralytics_block.__name__
                ultralytics_block.A2C2f = A2C2f

            if not hasattr(ultralytics_block, "ABlock"):
                class ABlock(C2f):
                    pass

                ABlock.__module__ = ultralytics_block.__name__
                ultralytics_block.ABlock = ABlock

            self.model = YOLO(model_path)
            self.names = {int(k): v.lower() for k, v in self.model.names.items()}
        except Exception as exc:
            print(f"YOLO load failed ({exc}). Running in passthrough mode.", flush=True)

        self.hand_label = self.config.get("hand_label", "hand").lower()
        self.scooper_label = self.config.get("scooper_label", "scooper").lower()
        self.pizza_label = self.config.get("pizza_label", "pizza").lower()

        self.violation_window = int(self.config.get("violation_window_frames", 30))
        self.scooper_grace = int(self.config.get("scooper_grace_frames", 15))
        self.inference_scale = float(self.config.get("inference_scale", 0.5))

        self.tracker = HandTracker()
        self.total_violations = 0
        self.db = ensure_db()
        Path(FRAME_SAVE_DIR).mkdir(parents=True, exist_ok=True)

        self.connection, self.channel = connect_rabbitmq()
        self.queue_frames = self.config.get("queue_frames", "frames")
        self.queue_results = self.config.get("queue_results", "results")
        self.channel.queue_declare(queue=self.queue_frames, durable=True)
        self.channel.queue_declare(queue=self.queue_results, durable=True)

    def process_message(self, ch, method, properties, body):
        msg = json.loads(body.decode("utf-8"))
        frame_id = int(msg["frame_id"])
        total_frames = int(msg.get("total_frames", 0) or 0)
        video_fps = float(msg.get("video_fps", 0.0) or 0.0)
        video_source = msg.get("video_source")
        image_b64 = msg["image_b64"]
        img_bytes = base64.b64decode(image_b64)
        img_array = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if frame is None:
            ch.basic_ack(delivery_tag=method.delivery_tag)
            return

        detections = self.run_detection(frame)
        violation = self.apply_logic(frame, frame_id, detections)

        payload = {
            "frame_id": frame_id,
            "timestamp": time.time(),
            "detections": detections,
            "violation": violation,
            "violation_count": self.total_violations,
            "roi": self.roi,
            "total_frames": total_frames,
            "video_fps": video_fps,
            "video_source": video_source,
        }

        ret, buf = cv2.imencode(".jpg", frame)
        if ret:
            payload["image_b64"] = base64.b64encode(buf.tobytes()).decode("ascii")

        self.channel.basic_publish(
            exchange="",
            routing_key=self.queue_results,
            body=json.dumps(payload).encode("utf-8"),
            properties=pika.BasicProperties(delivery_mode=2),
        )

        ch.basic_ack(delivery_tag=method.delivery_tag)

    def run_detection(self, frame) -> List[dict]:
        if self.model is None:
            return []
        resized = frame
        scale_x = scale_y = 1.0
        if 0.05 <= self.inference_scale < 1.0:
            height, width = frame.shape[:2]
            resized = cv2.resize(frame, (int(width * self.inference_scale), int(height * self.inference_scale)))
            scale_x = width / resized.shape[1]
            scale_y = height / resized.shape[0]

        results = self.model(resized, verbose=False)[0]
        detections = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            label = self.names.get(cls_id, str(cls_id))
            conf = float(box.conf[0])
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            x1 *= scale_x
            x2 *= scale_x
            y1 *= scale_y
            y2 *= scale_y
            detections.append(
                {
                    "label": label,
                    "conf": conf,
                    "bbox": [x1, y1, x2, y2],
                }
            )
        return detections

    def apply_logic(self, frame, frame_id: int, detections: List[dict]) -> bool:
        hands = [d for d in detections if d["label"] == self.hand_label]
        scoopers = [d for d in detections if d["label"] == self.scooper_label]
        pizzas = [d for d in detections if d["label"] == self.pizza_label]

        hand_data = []
        for hand in hands:
            x1, y1, x2, y2 = hand["bbox"]
            centroid = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            hand_data.append((centroid, hand["bbox"]))

        hand_centroids = [c for c, _ in hand_data]

        assignments = self.tracker.update(hand_centroids, frame_id)
        violation_triggered = False

        scooper_centroids = []
        for sc in scoopers:
            x1, y1, x2, y2 = sc["bbox"]
            scooper_centroids.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0))

        for track_id, centroid in assignments.items():
            track = self.tracker.tracks[track_id]
            in_roi = point_in_roi(centroid, self.roi)

            scooper_in_roi = any(point_in_roi(sc, self.roi) for sc in scooper_centroids)
            hand_bbox = self.find_hand_bbox(centroid, hand_data)
            scooper_overlap = any(bbox_iou(hand_bbox, sc["bbox"]) > 0.1 for sc in scoopers)

            if in_roi and (scooper_in_roi or scooper_overlap):
                track.scooper_recent_until = frame_id + self.scooper_grace

            if in_roi and not (frame_id <= track.scooper_recent_until):
                if not track.hand_in_roi:
                    track.hand_in_roi = True
                    track.roi_enter_frame = frame_id

            if track.hand_in_roi:
                hand_on_pizza = any(bbox_iou(hand_bbox, pz["bbox"]) > 0.1 for pz in pizzas)

                if hand_on_pizza:
                    if frame_id <= track.scooper_recent_until:
                        track.hand_in_roi = False
                        track.roi_enter_frame = -1
                    else:
                        violation_triggered = True
                        self.total_violations += 1
                        self.log_violation(frame, frame_id, detections)
                        track.hand_in_roi = False
                        track.roi_enter_frame = -1
                elif frame_id - track.roi_enter_frame > self.violation_window:
                    track.hand_in_roi = False
                    track.roi_enter_frame = -1

        self.draw_overlays(frame, detections, violation_triggered)
        return violation_triggered

    def find_hand_bbox(self, centroid, hand_data):
        if not hand_data:
            return [0, 0, 0, 0]
        best_bbox = hand_data[0][1]
        best_dist = None
        for c, bbox in hand_data:
            dist = np.linalg.norm(np.array(c) - np.array(centroid))
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_bbox = bbox
        return best_bbox

    def log_violation(self, frame, frame_id: int, detections: List[dict]):
        image_path = Path(FRAME_SAVE_DIR) / f"violation_{frame_id}.jpg"
        cv2.imwrite(str(image_path), frame)
        self.db.execute(
            "INSERT INTO violations (timestamp, frame_id, image_path, boxes_json) VALUES (?, ?, ?, ?)",
            (time.time(), frame_id, str(image_path), json.dumps(detections)),
        )
        self.db.commit()

    def draw_overlays(self, frame, detections: List[dict], violation: bool):
        roi_poly = np.array(self.roi, dtype=np.int32)
        cv2.polylines(frame, [roi_poly], isClosed=True, color=(0, 255, 255), thickness=2)

        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
            label = det["label"]
            color = (0, 200, 0)
            if label == self.hand_label:
                color = (255, 200, 0)
            elif label == self.scooper_label:
                color = (0, 200, 255)
            elif label == self.pizza_label:
                color = (200, 0, 255)
            if violation:
                color = (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                label,
                (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

        if violation:
            cv2.putText(
                frame,
                "VIOLATION",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                3,
            )

    def serve(self):
        self.channel.basic_qos(prefetch_count=1)
        self.channel.basic_consume(queue=self.queue_frames, on_message_callback=self.process_message)
        self.channel.start_consuming()


def main():
    service = DetectorService()
    service.serve()


if __name__ == "__main__":
    main()
