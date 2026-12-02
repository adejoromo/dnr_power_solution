# ALG 26. Build: docker build --build-arg VARIANT=cpu -t dnr-system:cpu .
ARG VARIANT=cpu

FROM python:3.11-slim AS cpu-base
RUN apt-get update && apt-get install -y --no-install-recommends gcc && rm -rf /var/lib/apt/lists/*

FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04 AS gpu-base
RUN apt-get update && apt-get install -y --no-install-recommends python3.11 python3-pip && rm -rf /var/lib/apt/lists/* \
    && ln -s /usr/bin/python3.11 /usr/local/bin/python

FROM cpu-base AS deps-cpu
ARG VARIANT
# CPU torch wheel: dependency matrix frozen inside the image
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

FROM gpu-base AS deps-gpu
RUN pip install --no-cache-dir torch

FROM deps-${VARIANT} AS build
WORKDIR /app
# Layer order for cache efficiency: manifest first, code second
COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir .
COPY dnr/ ./dnr/
COPY configs/ ./configs/
COPY tests/ ./tests/
COPY data/ ./data/
RUN dnr-validate data/ieee33 --selfcheck
USER nobody
EXPOSE 8000
ENTRYPOINT ["dnr"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
