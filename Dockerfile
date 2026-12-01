# syntax=docker/dockerfile:1
ARG SMAAS_BASE_IMAGE=python:3.11-slim-bookworm
FROM ${SMAAS_BASE_IMAGE}

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG TORCH_VERSION=2.6.0
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app
COPY requirements.txt ./
RUN python3 -m pip install --no-cache-dir \
    --trusted-host download.pytorch.org --trusted-host download-r2.pytorch.org --trusted-host pypi.org --trusted-host files.pythonhosted.org \
    "torch==${TORCH_VERSION}" --index-url "${TORCH_INDEX_URL}" \
    && python3 -m pip install --no-cache-dir \
    --trusted-host download.pytorch.org --trusted-host download-r2.pytorch.org --trusted-host pypi.org --trusted-host files.pythonhosted.org \
    --extra-index-url "${TORCH_INDEX_URL}" -r requirements.txt

COPY data_pipeline.py data_plane.py surrogate.py run.py ./
RUN mkdir -p /results /work \
    && useradd --uid 10001 --create-home smaas \
    && chown -R 10001:10001 /results /work

USER 10001
ENTRYPOINT ["python3", "/app/run.py"]
CMD ["--work-dir", "/work/results", "--samples", "1024", "--epochs", "50", "--device", "cpu"]
