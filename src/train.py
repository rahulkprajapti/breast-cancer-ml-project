"""Breast Cancer Classification — complete model training and tuning.

Run from the project root:
    python -m src.train

This module compares 11 candidate models (including a dummy baseline),
tunes the top three real classifiers, and saves the best fitted pipeline.
The final holdout test dataset is reserved for evaluate.py.
Educational project only; not a clinically validated diagnostic system.
"""

import hashlib
import json
from datetime import datetime, timezone

import joblib
import pandas as pd
import sklearn

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import (
    DATA_PATH,
    MODEL_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    TEST_SIZE,
    build_model_pipeline,
    evaluate_pipeline_cv,
    load_dataset,
    split_dataset,
    validate_dataset,
)

# --------------------------------------------------
# 1. CENTRALIZED CONFIGURATION
# --------------------------------------------------

CV_FOLDS = 5
TOP_MODELS = 3

# Reason: keep a consistent set of metrics across all experiment reports.
METRICS = [
    "accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"
]

DATA_DIR = PROJECT_ROOT / "data"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"


# ==================================================
# 2. MODEL REGISTRY
# ==================================================

def get_models():
    """Return independent classifiers and the appropriate scaling strategy."""

    # Reason: a dummy baseline establishes the minimum benchmark.
    # Linear and distance-based models require comparable feature scales.
    # Tree-based models generally do not need scaling.
    models = {
        "Dummy Classifier": (
            DummyClassifier(strategy="most_frequent"), "none"
        ),
        "Logistic Regression": (
            LogisticRegression(
                max_iter=3000, random_state=RANDOM_STATE
            ), "standard"
        ),
        "KNN": (
            KNeighborsClassifier(n_neighbors=5), "standard"
        ),
        "SVM": (
            SVC(kernel="rbf", C=1.0, random_state=RANDOM_STATE), "standard"
        ),
        "Decision Tree": (
            DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
            "none"
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=100, random_state=RANDOM_STATE, n_jobs=1
            ), "none"
        ),
        "AdaBoost": (
            AdaBoostClassifier(n_estimators=100, random_state=RANDOM_STATE),
            "none"
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(
                n_estimators=100, random_state=RANDOM_STATE
            ), "none"
        ),
    }

    # External boosting libraries are optional so the core project can still
    # run if one is missing. Install all three to compare all 11 models.
    # One worker avoids excessive nested CPU parallelism during CV.
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = (
            XGBClassifier(
                n_estimators=100, max_depth=3, learning_rate=0.1,
                eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1
            ), "none"
        )
    except ImportError:
        print("XGBoost skipped. Install with: python -m pip install xgboost")

    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = (
            LGBMClassifier(
                n_estimators=100, learning_rate=0.1,
                random_state=RANDOM_STATE, verbosity=-1, n_jobs=1
            ), "none"
        )
    except ImportError:
        print("LightGBM skipped. Install with: python -m pip install lightgbm")

    try:
        from catboost import CatBoostClassifier
        models["CatBoost"] = (
            CatBoostClassifier(
                iterations=100, learning_rate=0.1, verbose=False,
                random_seed=RANDOM_STATE, thread_count=1,
                allow_writing_files=False
            ), "none"
        )
    except ImportError:
        print("CatBoost skipped. Install with: python -m pip install catboost")

    return models


# ==================================================
# 3. HYPERPARAMETER SEARCH SPACE
# ==================================================

def get_parameter_grids():
    """Return compact, model-specific grids for initial tuning."""

    # Reason: the "model__" prefix targets the classifier inside the
    # preprocessing pipeline. This preserves fold-safe preprocessing.
    return {
        "Logistic Regression": {
            "model__C": [0.01, 0.1, 1, 10],
            "model__class_weight": [None, "balanced"],
        },
        "KNN": {
            "model__n_neighbors": [3, 5, 7, 11],
            "model__weights": ["uniform", "distance"],
        },
        "SVM": {
            "model__C": [0.1, 1, 10],
            "model__gamma": ["scale", 0.01, 0.1],
            "model__kernel": ["rbf"],
        },
        "Decision Tree": {
            "model__max_depth": [3, 5, 10],
            "model__min_samples_leaf": [1, 2, 5],
        },
        "Random Forest": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [5, 10, None],
            "model__min_samples_leaf": [1, 2],
        },
        "AdaBoost": {
            "model__n_estimators": [50, 100, 200],
            "model__learning_rate": [0.01, 0.1, 1.0],
        },
        "Gradient Boosting": {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [2, 3],
        },
        "XGBoost": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [3, 5],
            "model__learning_rate": [0.05, 0.1],
        },
        "LightGBM": {
            "model__n_estimators": [100, 200],
            "model__num_leaves": [15, 31],
            "model__learning_rate": [0.05, 0.1],
        },
        "CatBoost": {
            "model__iterations": [100, 200],
            "model__depth": [4, 6],
            "model__learning_rate": [0.05, 0.1],
        },
    }


# ==================================================
# 4. REUSABLE TRAINING PIPELINE
# ==================================================

def create_training_pipeline(model, scaler_type):
    """Attach a classifier to the existing preprocessing pipeline."""

    # Reason: raw input enters one pipeline; every transformer is fitted
    # independently in each CV training fold. The holdout remains untouched.
    # Feature selection and SMOTE are disabled for the initial comparison
    # to isolate the effect of changing the classifier.
    pipeline = build_model_pipeline(
        scaler_type=scaler_type,
        feature_selection=None,
        use_smote=False,
    )
    return pipeline.set_params(model=model)


# ==================================================
# 5. MODEL COMPARISON
# ==================================================

def train_all_models(X_train, y_train, models=None):
    """Compare baseline classifiers using training-only stratified CV."""

    if models is None:
        models = get_models()

    results = []

    for model_name, (model, scaler_type) in models.items():
        print(f"\nTraining: {model_name}", flush=True)

        pipeline = create_training_pipeline(model, scaler_type)

        # Reason: use identical folds and raw inputs for a fair comparison.
        scores = evaluate_pipeline_cv(
            pipeline, X_train, y_train, n_splits=CV_FOLDS
        )

        scores["Model"] = model_name
        results.append(scores)

    report = pd.DataFrame(results).set_index("Model")

    # Display recall first, but do not choose the final classifier solely
    # from recall: consider precision and ranking quality as well.
    return report.sort_values(
        ["recall", "average_precision", "f1"], ascending=False
    )


# ==================================================
# 6. HYPERPARAMETER TUNING AND MODEL SELECTION
# ==================================================

def tune_best_models(X_train, y_train, report, models=None):
    """Tune the three highest-ranked real classifiers on training data."""

    if models is None:
        models = get_models()

    # Reason: avoid tuning every algorithm exhaustively. Exclude dummy
    # classifier and shortlist using Average Precision, then Recall and F1.
    candidates = report.drop(index="Dummy Classifier", errors="ignore")
    top_models = candidates.sort_values(
        ["average_precision", "recall", "f1"], ascending=False
    ).head(TOP_MODELS).index.tolist()

    if not top_models:
        raise RuntimeError("No real classifier is available for tuning")

    print("\nSelected Models:", top_models, flush=True)
    grids = get_parameter_grids()
    cv = StratifiedKFold(
        n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )

    # Reason: Average Precision rewards ranking quality across the
    # precision-recall curve. Recall and F1 are also recorded.
    # This is a demonstration choice, not an optimized clinical decision rule.
    scoring = {
        "average_precision": "average_precision",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
    }

    best_model = None
    best_model_name = None
    best_score = -1.0
    best_parameters = None
    best_rank = None
    tuning_results = []

    for model_name in top_models:

        print(f"\nTuning: {model_name}", flush=True)
        model, scaler_type = models[model_name]

        # Enable probability estimation in tuned SVM so the serialized
        # classifier supports predict_proba for the educational API.
        if model_name == "SVM":
            model.set_params(probability=True)

        pipeline = create_training_pipeline(model, scaler_type)

        # Reason: GridSearchCV fits each configuration separately within CV
        # folds; refit trains the chosen configuration on all training rows.
        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=grids[model_name],
            scoring=scoring,
            cv=cv,
            refit="average_precision",
            n_jobs=1,
            error_score="raise",
        )
        grid_search.fit(X_train, y_train)

        i = grid_search.best_index_
        score = float(grid_search.best_score_)
        recall = float(grid_search.cv_results_["mean_test_recall"][i])
        precision = float(grid_search.cv_results_["mean_test_precision"][i])
        f1 = float(grid_search.cv_results_["mean_test_f1"][i])
        roc_auc = float(grid_search.cv_results_["mean_test_roc_auc"][i])

        params = grid_search.best_params_
        print("Best Parameters:", params)
        print("Best CV Average Precision:", round(score, 4))

        tuning_results.append({
            "Model": model_name,
            "Average Precision": score,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "ROC AUC": roc_auc,
            "Best Parameters": json.dumps(params),
            "Number of Configurations": len(grid_search.cv_results_["params"]),
        })

        # Select by Average Precision with Recall and F1 as tie-breakers.
        # The final test set is not used to select the winner.
        rank = (score, recall, f1)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_model = grid_search.best_estimator_
            best_model_name = model_name
            best_score = score
            best_parameters = params

    tuning_report = pd.DataFrame(tuning_results).sort_values(
        ["Average Precision", "Recall", "F1"], ascending=False
    )
    tuning_report.to_csv(DATA_DIR / "hyperparameter_tuning_report.csv", index=False)

    print("\n===== HYPERPARAMETER TUNING REPORT =====")
    print(tuning_report.drop(columns="Best Parameters").round(4).to_string(index=False))
    print("\n===== SELECTED MODEL =====")
    print("Model:", best_model_name)
    print("CV Average Precision:", round(best_score, 4))
    print("Parameters:", best_parameters)

    return best_model, best_model_name, best_score, best_parameters


# ==================================================
# 7. MODEL SERIALIZATION AND METADATA
# ==================================================

def save_model(model, model_name, score, parameters, feature_names):
    """Save the entire fitted pipeline and its reproducibility metadata."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Reason: save preprocessing and classifier together to avoid applying
    # different transformations in predict.py or FastAPI.
    # Only load trusted Joblib artifacts; deserialization can execute code.
    joblib.dump(model, MODEL_PATH)

    # Record schema, split configuration and dataset fingerprint so later
    # evaluation can verify the same dataset and input feature ordering.
    metadata = {
        "model_name": model_name,
        "cv_average_precision": float(score),
        "selection_metric": "average_precision",
        "best_parameters": parameters,
        "feature_names": list(feature_names),
        "number_of_features": len(feature_names),
        "target_mapping": {"0": "Benign", "1": "Malignant"},
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "dataset_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
        "sklearn_version": sklearn.__version__,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "final_test_evaluated": False,
        "educational_use_only": True,
    }
    with METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nModel Saved:", MODEL_PATH)
    print("Metadata Saved:", METADATA_PATH)


# ==================================================
# 8. MAIN EXECUTION
# ==================================================

def main():
    """Run the complete training, tuning and serialization workflow."""

    # Load, validate and split the original dataset.
    # Do not pass X_test or y_test into training, tuning or CV.
    df = load_dataset()
    validate_dataset(df)
    X_train, X_test, y_train, y_test = split_dataset(df)

    print("Training Shape:", X_train.shape)
    print("Reserved Testing Shape:", X_test.shape)

    # Build the model registry once and compare all available classifiers.
    models = get_models()
    report = train_all_models(X_train, y_train, models=models)

    print("\n===== COMPLETE MODEL COMPARISON =====")
    print(report[METRICS].round(4).to_string())

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    report_path = DATA_DIR / "all_models_comparison.csv"
    report.to_csv(report_path)
    print("\nReport Saved:", report_path)

    # Tune only the shortlisted real classifiers using training-only CV.
    best_model, name, score, params = tune_best_models(
        X_train, y_train, report, models=models
    )

    # Serialize the winning pipeline; evaluate.py will perform the final
    # holdout evaluation in the next project phase.
    save_model(best_model, name, score, params, X_train.columns)

    print("\n===== TRAINING AND TUNING COMPLETED =====")
    print("Final holdout evaluation is pending in evaluate.py.")


# Importing this module does not start training automatically.
if __name__ == "__main__":
    main()
