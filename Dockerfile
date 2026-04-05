# InferenceRouter2 — OpenAI-compatible API (CPU llamacpp / optional GPU via host or proxy)
FROM python:3.12-slim-bookworm

WORKDIR /app

# llama-cpp-python: manylinux wheels are usual on amd64; arm64 may need build toolchain
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        build-essential \
        cmake \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Respect .dockerignore (excludes .venv, .env, etc.)
COPY . .

ENV PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8089

EXPOSE 8089

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import os,urllib.request; p=os.environ.get('PORT','8089'); urllib.request.urlopen('http://127.0.0.1:%s/health' % p, timeout=5)"

CMD ["python", "serve.py"]
