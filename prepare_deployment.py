"""Generate Linux-friendly deployment requirements from the trained environment.

Run from the project root using the same virtual environment used for training:
    python prepare_deployment.py

Only the runtime dependencies and the selected classifier's library are included.
This avoids copying an entire Windows pip freeze into a Linux container.
"""

import json
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
metadata_path = ROOT / "models" / "model_metadata.json"

with metadata_path.open("r", encoding="utf-8") as file:
    metadata = json.load(file)

# Reason: scikit-learn serialized objects require compatible library versions.
# Pin the primary inference packages to the versions in the training environment.
packages = [
    "numpy", "scipy", "pandas", "scikit-learn", "joblib",
    "threadpoolctl", "fastapi", "uvicorn", "pydantic"
]
boosters = {
    "XGBoost": "xgboost",
    "LightGBM": "lightgbm",
    "CatBoost": "catboost",
}
if metadata["model_name"] in boosters:
    packages.append(boosters[metadata["model_name"]])

if version("scikit-learn") != metadata["sklearn_version"]:
    raise RuntimeError("Use the same virtual environment that trained the saved model.")

requirements = "\n".join(f"{package}=={version(package)}" for package in packages) + "\n"
target = ROOT / "requirements-deploy.txt"
target.write_text(requirements, encoding="utf-8")

print("Deployment requirements saved:", target)
print("Python version:", f"{sys.version_info.major}.{sys.version_info.minor}")
print(requirements)
