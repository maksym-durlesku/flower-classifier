# Stage 1: install the packages and get the model. Only the results are copied
# to the final image, which keeps it smaller.
FROM python:3.13-slim AS builder
WORKDIR /app
ENV PATH=/venv/bin:$PATH PYTHONPATH=/app/src

# Requirements first: Docker reuses this slow step when only the code changes
COPY requirements.txt .
RUN python -m venv /venv && pip install --no-cache-dir -r requirements.txt

# Download the model version of conf/config.yaml from Hugging Face
COPY conf ./conf
COPY src ./src
RUN python -m flower_classifier.flower_registry

# Stage 2: the image that runs
FROM python:3.13-slim
WORKDIR /app
ENV PATH=/venv/bin:$PATH \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2

# Run without administrator rights
RUN useradd --create-home app

COPY --from=builder /venv /venv
COPY conf ./conf
COPY src ./src
# Writable, as another MODEL_VERSION is downloaded to this folder at the start
COPY --from=builder --chown=app /app/models ./models

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["uvicorn", "flower_classifier.flower_web:app", "--host", "0.0.0.0", "--port", "8000"]
