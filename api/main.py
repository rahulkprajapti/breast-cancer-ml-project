"""FastAPI service for the educational Breast Cancer Classification project.

Save this file as api/main.py. Run from the project root:
    python -m uvicorn api.main:app --reload

Swagger UI: http://127.0.0.1:8000/docs

Optional environment variables:
    API_KEY          Secret key for prediction endpoints (X-API-Key header).
    REQUIRE_API_KEY  Set to true in a public deployment; fail closed if no key.
    CORS_ORIGINS     Comma-separated trusted frontend origins, if needed.

Educational model demonstration only, not a clinical diagnostic service.
Do not send real patient data to a public demonstration API.
"""

import logging
import os
import secrets
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Body, Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from src.predict import (
    DISCLAIMER,
    MAX_BATCH_SIZE,
    get_predictor,
    get_sample_record,
)

logger = logging.getLogger(__name__)

# ==================================================
# 1. SERVICE CONFIGURATION AND STARTUP
# ==================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the model once when the API process starts."""

    # Reason: fail at startup if a protected deployment has no API key.
    key = os.environ.get("API_KEY", "")
    require_key = os.environ.get("REQUIRE_API_KEY", "").lower() in {
        "1", "true", "yes"
    }
    if require_key and not key:
        raise RuntimeError("REQUIRE_API_KEY is enabled but API_KEY is missing.")

    app.state.api_key = key

    # Reason: preload the trusted fitted pipeline instead of loading it on
    # every request. A missing or incompatible model prevents startup.
    app.state.predictor = get_predictor()
    logger.info("Educational prediction model loaded.")
    yield


app = FastAPI(
    title="Breast Cancer Classification API",
    description=(
        "ML engineering demonstration using a public educational dataset. "
        "Not a medical diagnostic service. Do not submit real patient data."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Reason: browsers can call the API from specifically authorized frontend
# origins. No permissive cross-origin policy is enabled by default.
origins = [
    origin.strip()
    for origin in os.environ.get("CORS_ORIGINS", "").split(",")
    if origin.strip()
]
if origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key"],
    )


# ==================================================
# 2. REQUEST SECURITY
# ==================================================

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(
    request: Request,
    supplied_key: str | None = Depends(api_key_header),
):
    """Require the configured secret for inference requests."""

    # Local development can run without a key. For public deployment,
    # configure both API_KEY and REQUIRE_API_KEY=true.
    expected_key = request.app.state.api_key

    if expected_key and (
        supplied_key is None
        or not secrets.compare_digest(
            supplied_key.encode("utf-8"), expected_key.encode("utf-8")
        )
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key.",
        )


# ==================================================
# 3. RESPONSE SCHEMAS
# ==================================================

class PredictionResponse(BaseModel):
    """Stable response contract for clients such as React or Node.js."""

    prediction: int = Field(ge=0, le=1)
    predicted_class: str
    benign_probability: float = Field(ge=0, le=1)
    malignant_probability: float = Field(ge=0, le=1)
    model_name: str
    educational_use_only: bool
    disclaimer: str


class BatchPredictionResponse(BaseModel):
    """Response containing the count and ordered prediction results."""

    count: int = Field(ge=1, le=MAX_BATCH_SIZE)
    predictions: list[PredictionResponse]


# ==================================================
# 4. INFORMATION AND HEALTH ENDPOINTS
# ==================================================

@app.get("/", tags=["Service"])
def root():
    return {
        "service": "Breast Cancer Classification API",
        "version": app.version,
        "documentation": "/docs",
        "health": "/health",
        "disclaimer": DISCLAIMER,
    }


@app.get("/health", tags=["Service"])
def health(request: Request):
    """Readiness check for local testing and cloud deployment."""

    predictor = getattr(request.app.state, "predictor", None)

    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not initialized.",
        )

    return {
        "status": "healthy",
        "model_loaded": True,
        "model_name": predictor.metadata["model_name"],
    }


@app.get("/schema", tags=["Service"])
def feature_schema(request: Request):
    """Expose the trained feature names and input constraints."""

    predictor = request.app.state.predictor

    return {
        "number_of_features": len(predictor.feature_names),
        "feature_names": predictor.feature_names,
        "input_type": "JSON object containing all feature names",
        "value_type": "finite, non-negative numbers",
        "class_mapping": {"0": "Benign", "1": "Malignant"},
        "maximum_batch_size": MAX_BATCH_SIZE,
        "disclaimer": DISCLAIMER,
    }


@app.get("/sample", tags=["Service"])
def sample(request: Request):
    """Return one public educational example for Swagger testing."""

    predictor = request.app.state.predictor

    # Reason: reuse the sample provider from predict.py. Do not ask for or
    # return personal patient details.
    return get_sample_record(predictor.feature_names)


# ==================================================
# 5. SINGLE PREDICTION ENDPOINT
# ==================================================

@app.post(
    "/predict",
    response_model=PredictionResponse,
    dependencies=[Depends(require_api_key)],
    tags=["Inference"],
)
def predict(
    request: Request,
    record: dict[str, Any] = Body(...),
):
    """Predict the model class and scores for a single feature object."""

    # Reason: the existing prediction service validates names, numeric
    # values and training order. No duplicated preprocessing in the API.
    try:
        return request.app.state.predictor.predict_one(record)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
    except Exception:
        # Reason: do not return internal exceptions, filesystem paths
        # or stack traces to callers. Do not log raw request records.
        logger.error("Prediction failed.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed.",
        ) from None


# ==================================================
# 6. BATCH PREDICTION ENDPOINT
# ==================================================

@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    dependencies=[Depends(require_api_key)],
    tags=["Inference"],
)
def batch_predict(
    request: Request,
    records: list[dict[str, Any]] = Body(...),
):
    """Predict an ordered batch containing 1 to 100 valid records."""

    try:
        predictions = request.app.state.predictor.predict_batch(records)
        return {
            "count": len(predictions),
            "predictions": predictions,
        }
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
    except Exception:
        logger.error("Batch prediction failed.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Batch prediction failed.",
        ) from None
