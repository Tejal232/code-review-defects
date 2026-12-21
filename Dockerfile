FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# git is needed by GitPython at runtime; default-jre lets the SpotBugs
# baseline run against pre-built jars inside the same compose network.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
# Torch is guarded and optional for serving retrieval-only mode.
RUN pip install --no-cache-dir fastapi "uvicorn[standard]" pydantic numpy GitPython javalang

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps -e .

EXPOSE 8000
CMD ["uvicorn", "crdefects.serve:app", "--host", "0.0.0.0", "--port", "8000"]
