# ALG 26: DNR PPO-MoE image — CPU and GPU variants from one Dockerfile.
#
# Build:
#   CPU:  docker build --build-arg VARIANT=cpu  -t dnr-system:cpu  .
#   GPU:  docker build --build-arg VARIANT=gpu  -t dnr-system:gpu  .
#
# The image is layered for cache efficiency:
#   1. dependency manifest (pyproject.toml) — changes rarely
#   2. application code — changes often
#   3. canonical data assets
#   4. smoke test: dnr validate runs inside the image before tagging
#
# Volumes carry all durable state (data/, checkpoints/, reports/, uploads/)
# so the container is fully disposable and upgrades are image-pull + restart.

ARG VARIANT=cpu

# ----- CPU base ---------------------------------------------------------
FROM python:3.11-slim AS cpu-base
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc build-essential && \
    rm -rf /var/lib/apt/lists/*

# ----- GPU base ---------------------------------------------------------
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 AS gpu-base
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-dev python3-pip build-essential && \
    rm -rf /var/lib/apt/lists/* && \
    ln -sf /usr/bin/python3.11 /usr/local/bin/python && \
    ln -sf /usr/bin/python3.11 /usr/local/bin/python3

# ----- install torch (variant-specific wheel) ---------------------------
FROM cpu-base AS deps-cpu
RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu

FROM gpu-base AS deps-gpu
RUN pip install --no-cache-dir torch

# ----- shared build stage -----------------------------------------------
FROM deps-${VARIANT} AS build
WORKDIR /app

# Layer 1: dependency manifest first (best cache reuse)
COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir -e ".[dev]"

# Layer 2: application code
COPY dnr/     ./dnr/
COPY configs/ ./configs/
COPY tests/   ./tests/
COPY scripts/ ./scripts/

# Layer 3: canonical data assets (raw/ excluded by .dockerignore)
COPY data/    ./data/

# Layer 4: smoke test — if this fails the image is not tagged
RUN python -m dnr.cli validate data/ieee33 --selfcheck

# Non-root user for production safety
RUN useradd -m appuser
USER appuser

EXPOSE 8000
ENTRYPOINT ["python", "-m", "dnr.cli"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
