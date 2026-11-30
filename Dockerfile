# syntax=docker/dockerfile:1
ARG SMAAS_BASE_IMAGE=smaas-base:latest
FROM ${SMAAS_BASE_IMAGE}

ARG TORCH_INDEX_URL=https://pypi.org/simple
ARG TORCH_VERSION=2.6.0
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app
COPY requirements.txt ./
RUN python3 -m pip install --no-cache-dir "torch==${TORCH_VERSION}" --index-url "${TORCH_INDEX_URL}" \
    && python3 -m pip install --no-cache-dir -r requirements.txt

COPY data_pipeline.py data_plane.py surrogate.py run.py ./
RUN mkdir -p /results \
    && useradd --uid 10001 --create-home smaas \
    && chown 10001:10001 /results

USER 10001
ENTRYPOINT ["python3", "/app/run.py"]
CMD ["--work-dir", "/results", "--samples", "1024", "--epochs", "50", "--device", "cuda"]
