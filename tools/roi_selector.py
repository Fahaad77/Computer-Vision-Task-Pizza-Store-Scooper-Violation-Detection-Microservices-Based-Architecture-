import argparse
import json
import os

import cv2


CONFIG_PATH = os.environ.get("APP_CONFIG", "configs/app_config.json")
FRAME_SNAPSHOT = os.environ.get("ROI_FRAME_PATH", "tools/roi_frame.jpg")


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_config(config):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="Disable GUI and prompt for points.")
    parser.add_argument("--points", type=str, help="JSON list of [x, y] points to save.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config()
    video_source = config.get("video_source")
    if not video_source:
        raise ValueError("video_source is required in config")

    cap = cv2.VideoCapture(video_source)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Failed to read frame from {video_source}")

    if args.points:
        config["roi_polygon"] = json.loads(args.points)
        save_config(config)
        print("Saved ROI polygon from --points.")
        return

    if args.headless or os.environ.get("HEADLESS") == "1":
        cv2.imwrite(FRAME_SNAPSHOT, frame)
        print(f"Saved snapshot to {FRAME_SNAPSHOT}")
        raw = input("Paste ROI points as JSON list (e.g. [[x,y],[x,y],[x,y]]), or press Enter to skip: ").strip()
        if raw:
            config["roi_polygon"] = json.loads(raw)
            save_config(config)
            print("Saved ROI polygon to config.")
        else:
            print("No points provided. Exiting without saving.")
        return

    points = []

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append([x, y])
            cv2.circle(frame, (x, y), 4, (0, 255, 255), -1)
            if len(points) > 1:
                cv2.line(frame, tuple(points[-2]), tuple(points[-1]), (0, 255, 255), 2)
            cv2.imshow("ROI Selector", frame)

    cv2.imshow("ROI Selector", frame)
    cv2.setMouseCallback("ROI Selector", on_click)

    print("Click to add ROI polygon points. Press 's' to save, 'c' to clear, 'q' to quit.")
    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            if len(points) >= 3:
                config["roi_polygon"] = points
                save_config(config)
                print("Saved ROI polygon to config.")
                break
            print("Need at least 3 points to form a polygon.")
        elif key == ord("c"):
            points.clear()
            cap = cv2.VideoCapture(video_source)
            ok, frame = cap.read()
            cap.release()
            if ok:
                cv2.imshow("ROI Selector", frame)
        elif key == ord("q"):
            print("Exited without saving.")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
