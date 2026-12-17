# CPU image by default. For an NVIDIA GPU:
#   docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu121 -t recon3d .
#   docker run --gpus all -p 8000:8000 -v hf-cache:/root/.cache/huggingface recon3d
FROM python:3.11-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libegl1 libgomp1 libusb-1.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install --no-cache-dir torch --index-url ${TORCH_INDEX}
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY recon3d ./recon3d
COPY viewer ./viewer

ENV RECON_WORKDIR=/tmp/recon3d_jobs
EXPOSE 8000
CMD ["uvicorn", "recon3d.api:app", "--host", "0.0.0.0", "--port", "8000"]
