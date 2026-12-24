# syntax=docker/dockerfile:1
# Not 3.15: onnxruntime, which faster-whisper needs, has no build for it yet
FROM python:3.14-slim-trixie

WORKDIR /workspace

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && useradd -m -u 1001 waas \
    && install -d -o waas -g waas upload-shared-tmp

# Mounting a volume on whisper/ would create .cache as root, but Hugging Face writes there to download models
RUN install -d -o waas -g waas /home/waas/.cache /home/waas/.cache/whisper

COPY src src
COPY worker-settings.py gunicorn.conf.py /workspace/

USER waas
CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:3000", "--log-file=-", "src.main:app"]
