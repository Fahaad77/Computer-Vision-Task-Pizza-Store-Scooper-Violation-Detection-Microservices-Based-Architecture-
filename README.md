# Pizza Scooper Violation Detection (Microservices)

This project implements a microservices pipeline for detecting scooper violations in a pizza store. It reads video frames, runs object detection, applies ROI-based logic, and streams annotated output to a frontend.

## Services
- **Frame Reader**: Reads video frames and publishes to RabbitMQ.
- **Detector**: Runs YOLO inference, applies violation logic, stores violation frames + metadata in SQLite.
- **Streamer**: Serves MJPEG stream + REST metadata + WebSocket updates.
- **RabbitMQ**: Message broker.

## Quick Start (Docker Compose)
1. Set the ROI polygon in `configs/app_config.json`.
2. Update `video_source` in `configs/app_config.json` to the desired video.
3. Run:
   ```bash
   docker compose up --build
   ```
4. Open `http://localhost:8000`.

RabbitMQ management UI: `http://localhost:15672` (guest/guest).

## Local Run (Python)
1. Create a venv and install requirements:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Start RabbitMQ locally or via Docker:
   ```bash
   docker run -p 5672:5672 -p 15672:15672 rabbitmq:3-management
   ```
3. In three terminals:
   ```bash
   python -m services.frame_reader.main
   python -m services.detector.main
   python -m services.streamer.main
   ```

## Configuration
Edit `configs/app_config.json`:
- `video_source`: path to input video.
- `roi_polygon`: list of polygon points (x, y) for the protein container.
- `frame_publish_fps`: publishing FPS to reduce load.
- `violation_window_frames`: frames to wait before clearing a ROI touch without a pizza interaction.
- `scooper_grace_frames`: frames after scooper presence to treat as safe.

## Violation Logic (Heuristic)
- If a hand enters ROI without scooper usage, it becomes a pending event.
- If that hand later touches pizza within the window **without** a scooper, it is a violation.
- If the hand leaves without touching pizza within the window, no violation (cleaning case).
- Multiple hands are tracked independently (simple centroid tracking).

## Outputs
- Annotated stream at `/video.mjpg`.
- REST metadata at `/api/violations`.
- WebSocket live updates at `/ws`.
- Violation frames stored in `db/violation_frames` with metadata in `db/violations.db`.

## Notes
- The model file `yolo12m-v2.pt` is used by default.
- If labels differ from `hand`, `scooper`, `pizza`, update them in `configs/app_config.json`.
- ROI should be drawn tightly around the protein container area.
### ROI helper
You can set the ROI by clicking directly on the first frame:
```bash
python tools/roi_selector.py
```
If you are running without GUI support, use headless mode:
```bash
python tools/roi_selector.py --headless
```
If you already have `tools/roi_frame.jpg` and want to click the points and print them:
```bash
python tools/roi_clicker.py
```
