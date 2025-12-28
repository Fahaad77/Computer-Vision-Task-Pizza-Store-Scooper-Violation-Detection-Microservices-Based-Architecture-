FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY services /app/services
COPY configs /app/configs
COPY frontend /app/frontend
COPY yolo12m-v2.pt /app/yolo12m-v2.pt

ENV APP_CONFIG=/app/configs/app_config.json

CMD ["python", "-m", "services.streamer.main"]
