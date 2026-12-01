# ASHAA backend + web gateway image (one image, two commands - see docker-compose.yml).
# Multi-arch: builds on linux/arm64 (t4g) and linux/amd64.
# Chainlit, notebook, pytest and ruff are left out on purpose: the public front door is the
# website gateway (src/api/web.py), and every MB of RAM counts on a 2 GB instance.

# ---------- builder: install Python deps into a venv ----------
FROM python:3.11-slim AS builder

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

COPY requirements.txt /tmp/requirements.txt
RUN grep -v -E '^(chainlit|notebook|ipykernel|pytest|ruff)([~=<>[:space:]]|$)' /tmp/requirements.txt > /tmp/requirements.runtime.txt \
    && pip install -r /tmp/requirements.runtime.txt \
    && python -m spacy download en_core_web_sm

# ---------- runtime ----------
FROM python:3.11-slim

# tesseract-ocr: the lab-report reader shells out to the binary (pytesseract is only a wrapper)
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 asha

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app
COPY --chown=asha:asha src ./src
COPY --chown=asha:asha config ./config
COPY --chown=asha:asha website ./website
# data/ holds the SQLite conversation store and the spend ledger; compose mounts a named volume here
RUN mkdir -p /app/data && chown asha:asha /app/data

USER asha
EXPOSE 8000 8080

# Default command = the API. The web gateway service overrides it in docker-compose.yml.
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
