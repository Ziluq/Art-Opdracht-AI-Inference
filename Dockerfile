ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}

# Empty TORCH_INDEX: the base image already has PyTorch (AMD). CUDA 12.6 also works on older drivers.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu126
ARG TORCH_VERSION=2.14.1
# Must match torch. Needed by Qwen-Image (Qwen3VL processor).
ARG TORCHVISION_VERSION=0.29.1

RUN if [ -n "$TORCH_INDEX" ]; then \
      python3 -m pip install --break-system-packages --no-cache-dir "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --index-url "$TORCH_INDEX"; \
    fi
# Only for AMD on Windows: reaches the GPU through WSL's /dev/dxg, so the host needs no ROCm.
ARG ROCDXG_VERSION=
RUN if [ -n "$ROCDXG_VERSION" ]; then       python3 -c "import urllib.request as u; u.urlretrieve('https://github.com/ROCm/librocdxg/releases/download/v$ROCDXG_VERSION/rocdxg-roct_${ROCDXG_VERSION}_amd64.deb', '/tmp/rocdxg.deb')"       && dpkg -i /tmp/rocdxg.deb && rm /tmp/rocdxg.deb;     fi
COPY app/requirements.txt /app/requirements.txt
RUN python3 -m pip install --break-system-packages --no-cache-dir -r /app/requirements.txt

RUN id -u 1000 >/dev/null 2>&1 || useradd -u 1000 -M app; \
    mkdir -p /models /loras /home/app && chown -R 1000:1000 /models /loras /home/app
COPY app/server.py /app/server.py

USER 1000
WORKDIR /app
ENV HOME=/home/app PYTHONUNBUFFERED=1 MODELS_DIR=/models HF_HOME=/models
EXPOSE 8000
CMD ["python3", "server.py"]
