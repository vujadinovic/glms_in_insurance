# Image for the claim frequency API and web page.
# Build:  docker build -t freq-model .
# Run:    docker run --rm -p 7860:7860 freq-model   -> http://localhost:7860
# The server listens on $PORT (default 7860). Render sets PORT in render.yaml.

FROM python:3.14-slim

# No .pyc files, and logs go straight to the console.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# XGBoost needs the OpenMP runtime, which the slim image does not have.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Do not run the server as root: a normal user with uid 1000.
RUN useradd --create-home --uid 1000 user
WORKDIR /app

# Dependencies first: this layer is rebuilt only when requirements-api.txt changes.
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# Then the code and the models (they change more often).
COPY src/ src/
COPY app/ app/
COPY artifacts/ artifacts/

# The package is used from src/ without installation, so config.PROJECT_ROOT is /app.
ENV PYTHONPATH=/app/src:/app \
    ARTIFACTS_DIR=/app/artifacts

USER user
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\", \"7860\")}/health', timeout=4)"

# The shell reads PORT; exec makes uvicorn the main process, so it gets the stop signal.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
