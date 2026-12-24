# syntax=docker/dockerfile:1
FROM python:3.15-slim-trixie

WORKDIR /workspace

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# CPU build of torch: the default one drags in several GB of CUDA libraries (see Dockerfile.gpu)
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && useradd -m -u 1001 waas \
    && install -d -o waas -g waas upload-shared-tmp

COPY src src
COPY worker-settings.py gunicorn.conf.py /workspace/

USER waas
CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:3000", "--log-file=-", "src.main:app"]
