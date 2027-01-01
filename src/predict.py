"""Reusable inference module for the educational Breast Cancer project.

Run a public-dataset demonstration:
    python -m src.predict

Enter feature values manually:
    python -m src.predict --manual

Create a reusable example JSON file:
    python -m src.predict --write-sample

Predict from a JSON object or an array of objects:
    python -m src.predict --input data/sample_prediction.json

The trained pipeline applies its own fitted preprocessing. Never refit
scalers, feature selectors, PCA or any other model component at inference.
Educational demonstration only; not a medical diagnostic system.
"""

import argparse
import json
from collections.abc import Mapping
from functools import lru_cache
from numbers import Real
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

# ==================================================
# 1. INFERENCE CONFIGURATION
# ==================================================

# Reason: derive paths from the file location, not the terminal's working directory.
# No training CSV is required for normal production inference.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
SAMPLE_PATH = PROJECT_ROOT / "data" / "sample_prediction.json"

CLASS_NAMES = {0: "Benign", 1: "Malignant"}
MAX_BATCH_SIZE = 100
DISCLAIMER = (
    "Educational model output only. Not a clinical diagnosis or an "
    "individual medical risk estimate."
)


# ==================================================
# 2. PREDICTION SERVICE
# ==================================================

class BreastCancerPredictor:
    """Load the fitted pipeline once and validate incoming feature records."""

    def __init__(self, model_path=MODEL_PATH, metadata_path=METADATA_PATH):
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)

        # Reason: validate artifact availability before serving requests.
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}. Run python -m src.train first."
            )
        if not self.metadata_path.is_file():
            raise FileNotFoundError(f"Model metadata not found: {self.metadata_path}")

        with self.metadata_path.open("r", encoding="utf-8") as file:
            self.metadata = json.load(file)

        # Reason: Joblib model compatibility across scikit-learn versions
        # is not guaranteed. Use the same version as the training environment.
        training_version = self.metadata.get("sklearn_version")
        if training_version != sklearn.__version__:
            raise RuntimeError(
                f"scikit-learn version mismatch: expected {training_version}, "
                f"found {sklearn.__version__}."
            )

        self.feature_names = self.metadata.get("feature_names")

        # Reason: ensure the saved feature schema is complete and unique.
        if (
            not isinstance(self.feature_names, list)
            or len(self.feature_names) != 30
            or not all(isinstance(name, str) for name in self.feature_names)
            or len(set(self.feature_names)) != len(self.feature_names)
            or self.metadata.get("number_of_features") != len(self.feature_names)
        ):
            raise ValueError("Invalid feature schema in model metadata.")

        # SECURITY: Joblib/Pickle can execute code during deserialization.
        # Load only trusted, locally generated training artifacts.
        self.model = joblib.load(self.model_path)

        expected_order = getattr(self.model, "feature_names_in_", None)
        if expected_order is None or list(expected_order) != self.feature_names:
            raise ValueError("Model input feature order does not match metadata.")

        classes = list(self.model.classes_)
        if set(classes) != {0, 1} or len(classes) != 2:
            raise ValueError(f"Unexpected model classes: {classes}")
        if not callable(getattr(self.model, "predict_proba", None)):
            raise RuntimeError("The saved model does not support probability estimates.")

        # Reason: map probabilities using the class labels, not assumed positions.
        self.benign_index = classes.index(0)
        self.malignant_index = classes.index(1)

    # ==================================================
    # 3. INPUT VALIDATION AND SCHEMA ORDERING
    # ==================================================

    def validate_record(self, record):
        """Validate a single mapping of feature names to numerical values."""

        if not isinstance(record, Mapping):
            raise ValueError("Each record must be a JSON object or dictionary.")

        expected = set(self.feature_names)
        actual = set(record.keys())

        missing = expected - actual
        extra = actual - expected

        if missing:
            raise ValueError(f"Missing features: {sorted(missing)}")
        if extra:
            raise ValueError(f"Unexpected features: {sorted(extra, key=str)}")

        validated = {}

        # Reason: reorder fields using the exact training schema. Never rely
        # on the order of keys in an API request.
        for name in self.feature_names:
            value = record[name]

            # Reject booleans, strings, null values and other non-numeric inputs.
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise ValueError(f"Feature '{name}' must be a number.")

            try:
                value = float(value)
            except (ValueError, TypeError, OverflowError) as error:
                raise ValueError(f"Feature '{name}' is outside numerical limits.") from error

            # All source dataset measurements are non-negative and finite.
            # This is structural validation, not clinical plausibility validation.
            if not np.isfinite(value):
                raise ValueError(f"Feature '{name}' must be finite.")
            if value < 0:
                raise ValueError(f"Feature '{name}' cannot be negative.")

            validated[name] = value

        return validated

    # ==================================================
    # 4. BATCH PREDICTION
    # ==================================================

    def predict_batch(self, records):
        """Return model predictions for one or more validated records."""

        if not isinstance(records, (list, tuple)) or not records:
            raise ValueError("Provide a non-empty array of records.")
        if len(records) > MAX_BATCH_SIZE:
            raise ValueError(f"Batch size must not exceed {MAX_BATCH_SIZE} records.")

        rows = [self.validate_record(record) for record in records]

        # Reason: supply raw features in the training order. The saved
        # pipeline performs scaling and any fitted transformations internally.
        features = pd.DataFrame(rows, columns=self.feature_names, dtype=float)

        labels = self.model.predict(features)
        probabilities = self.model.predict_proba(features)

        if (
            probabilities.shape != (len(rows), 2)
            or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or np.any(probabilities > 1)
            or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
        ):
            raise RuntimeError("The model returned invalid class probabilities.")

        results = []
        for label, row_probabilities in zip(labels, probabilities):
            label = int(label)

            # The model's predict() determines its class. Probabilities are
            # separate model estimates and may not be perfectly calibrated.
            results.append({
                "prediction": label,
                "predicted_class": CLASS_NAMES[label],
                "benign_probability": float(row_probabilities[self.benign_index]),
                "malignant_probability": float(row_probabilities[self.malignant_index]),
                "model_name": self.metadata["model_name"],
                "educational_use_only": True,
                "disclaimer": DISCLAIMER,
            })

        return results

    # ==================================================
    # 5. SINGLE RECORD PREDICTION
    # ==================================================

    def predict_one(self, record):
        """Predict one record through the same batch implementation."""

        # Reason: reuse the validation and prediction logic.
        return self.predict_batch([record])[0]


# ==================================================
# 6. REUSABLE PUBLIC FUNCTIONS
# ==================================================

@lru_cache(maxsize=1)
def get_predictor():
    """Cache one predictor per Python process."""

    # Reason: loading the model on every request adds unnecessary latency.
    # Restart the process after replacing the model artifacts.
    return BreastCancerPredictor()


def predict_one(record):
    """Reusable entry point for future FastAPI endpoints."""
    return get_predictor().predict_one(record)


def predict_batch(records):
    """Reusable entry point for future batch API endpoints."""
    return get_predictor().predict_batch(records)


# ==================================================
# 7. LOCAL DEMONSTRATION AND MANUAL INPUT
# ==================================================

def get_sample_record(feature_names):
    """Use an existing public educational dataset row as an input example."""

    # Import the example dataset only when explicitly running a local demo.
    from sklearn.datasets import load_breast_cancer

    dataset = load_breast_cancer(as_frame=True)
    return {
        name: float(dataset.data.iloc[0][name])
        for name in feature_names
    }


def read_manual_record(feature_names):
    """Collect numerical inputs for all 30 features in the terminal."""

    record = {}
    print("Enter 30 numerical feature values (educational example only).")
    for name in feature_names:
        while True:
            raw_value = input(f"{name}: ")
            try:
                value = float(raw_value)
                if not np.isfinite(value) or value < 0:
                    raise ValueError
                record[name] = value
                break
            except ValueError:
                print("Enter a finite, non-negative number.")
    return record


# ==================================================
# 8. APPLICATION ENTRY POINT
# ==================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--manual", action="store_true", help="Enter 30 features")
    mode.add_argument("--write-sample", action="store_true", help="Create sample JSON")
    mode.add_argument("--input", type=Path, help="Read one or more records from JSON")
    args = parser.parse_args()

    predictor = get_predictor()

    if args.write_sample:
        # Reason: use a valid public sample so the feature schema can be
        # tested consistently in the CLI and future Swagger API.
        example = get_sample_record(predictor.feature_names)
        SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with SAMPLE_PATH.open("w", encoding="utf-8") as file:
            json.dump(example, file, indent=4)
        print("Sample JSON saved:", SAMPLE_PATH)
        return

    if args.manual:
        result = predictor.predict_one(read_manual_record(predictor.feature_names))
    elif args.input:
        with args.input.open("r", encoding="utf-8") as file:
            payload = json.load(file)

        if isinstance(payload, list):
            result = predictor.predict_batch(payload)
        else:
            result = predictor.predict_one(payload)
    else:
        result = predictor.predict_one(get_sample_record(predictor.feature_names))

    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()
