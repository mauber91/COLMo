FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    COLMO_CONFIG=/data/config.yaml

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md ./
COPY colmo ./colmo
COPY benchmarks ./benchmarks

RUN uv pip install --system --no-cache .

RUN mkdir -p /data
VOLUME ["/data"]

EXPOSE 8420

CMD ["colmo", "serve", "--host", "0.0.0.0", "--port", "8420"]
