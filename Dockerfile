# Match the Python major/minor version used to train the model.
ARG PYTHON_VERSION=3.14
FROM python:${PYTHON_VERSION}-slim

# Reason: isolate application files and avoid buffered container logs.
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    REQUIRE_API_KEY=true \
    OMP_NUM_THREADS=1

# Reason: Linux OpenMP runtime can be required by tree boosting libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy dependencies first to reuse Docker's build cache.
COPY requirements-deploy.txt .
RUN python -m pip install --no-cache-dir -r requirements-deploy.txt

# Reason: include only inference code and the trusted fitted model.
# The container does not train the model or require the training CSV.
RUN useradd --create-home --uid 10001 appuser
COPY --chown=appuser:appuser src/predict.py src/predict.py
COPY --chown=appuser:appuser api/main.py api/main.py
COPY --chown=appuser:appuser models/best_model.joblib models/best_model.joblib
COPY --chown=appuser:appuser models/model_metadata.json models/model_metadata.json

# Run the service without root privileges.
USER appuser
EXPOSE 8000

# Use the existing health endpoint for container readiness checks.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8000')+'/health',timeout=3).close()"

# Respect the host-provided PORT and forward signals to Uvicorn.
CMD ["sh", "-c", "exec python -m uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
