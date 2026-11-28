# syntax=docker/dockerfile:1
ARG SMAAS_BASE_IMAGE=smaas-base:latest
FROM ${SMAAS_BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app
COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -r requirements.txt

COPY data_pipeline.py data_plane.py surrogate.py run.py ./
RUN mkdir -p /app/results \
    && useradd --uid 10001 --create-home smaas \
    && chown -R 10001:10001 /app

USER 10001
ENTRYPOINT ["python3", "/app/run.py"]
CMD ["--work-dir", "/results", "--samples", "1024", "--epochs", "50", "--device", "cuda"]
