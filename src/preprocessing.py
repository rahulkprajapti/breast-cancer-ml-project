"""Breast cancer ML preprocessing — lessons 4.1 through 4.10 (final preprocessing phase).

Run from project root: python src/preprocessing.py
Optional slower wrapper-method demo: python src/preprocessing.py --full
All demo transformations are alternatives, not a chained preprocessing workflow.
For model selection use raw X_train and a Pipeline inside cross-validation.
Educational dataset only; not for clinical diagnosis.

Reading guide: Each section explains the purpose and reasoning.
All standalone demonstrations are independent experiments; do not apply
them sequentially. Actual training uses raw features and a complete pipeline.
For SMOTE: python -m pip install imbalanced-learn

"""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.feature_selection import (
    VarianceThreshold, SelectKBest, f_classif, mutual_info_classif,
    SequentialFeatureSelector, RFE, RFECV, SelectFromModel,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler

# 4.1 — PROJECT CONFIGURATION
# Reason: Centralizing paths, schema and random settings keeps training and deployment consistent.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "breast_cancer.csv"
MODEL_DIR = PROJECT_ROOT / "models"
TARGET_COLUMN = "target"
RANDOM_STATE = 42
TEST_SIZE = 0.2
# Use the known dataset schema rather than CSV column order to keep training and inference consistent.
EXPECTED_FEATURES = list(load_breast_cancer().feature_names)
VALID_TARGET_VALUES = {0, 1}  # CSV already remapped: 0 benign, 1 malignant


# 4.1 — DATA LOADING
# Reason: A reusable CSV loading function avoids duplicating code in train.py.
def load_dataset() -> pd.DataFrame:
    # Fail explicitly if the dataset path is invalid.
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


# 4.2 — DATA VALIDATION
# Reason: Reject invalid data before training. This strict validation suits the clean educational dataset.
def validate_dataset(df: pd.DataFrame) -> None:
    # Require the correct input type and a non-empty dataset.
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame")
    if df.empty:
        raise ValueError("Dataset is empty")
    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names found")
    # Set difference identifies missing or unexpected columns.
    expected = set(EXPECTED_FEATURES) | {TARGET_COLUMN}
    missing = expected - set(df.columns)
    extra = set(df.columns) - expected
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if extra:
        raise ValueError(f"Unexpected columns: {sorted(extra)}")
    # Fail fast on missing values; if imputation is needed, use a fold-safe pipeline.
    if df.isna().any().any():
        raise ValueError("Missing values detected")
    # All features are numerical; reject strings and other non-numeric types.
    non_numeric = df.select_dtypes(exclude="number").columns.tolist()
    if non_numeric:
        raise ValueError(f"Non-numeric columns: {non_numeric}")
    # NaN and infinity can break numerical models and scalers.
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError("Infinite values detected")
    # Both expected binary classes must be present. The CSV labels were already remapped.
    if set(df[TARGET_COLUMN].unique()) != VALID_TARGET_VALUES:
        raise ValueError("Expected both target classes: 0 and 1")
    # Duplicate observations across splits may cause data leakage.
    # Investigate duplicates rather than deleting them blindly.
    duplicates = df.duplicated().sum()
    if duplicates:
        raise ValueError(
            f"{duplicates} duplicate records found; investigate before splitting"
        )
    if df[EXPECTED_FEATURES].duplicated().any():
        raise ValueError("Repeated feature rows found; investigate before splitting")
    print("Dataset Validation Passed Successfully")


# 4.3 — TRAIN-TEST SPLIT
# Reason: Reserve the test set for final evaluation; fit preprocessing only on training data.
def split_dataset(df: pd.DataFrame) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.Series, pd.Series
]:
    # Explicit column order and copies prevent schema inconsistencies and accidental mutation.
    X = df[EXPECTED_FEATURES].copy()
    y = df[TARGET_COLUMN].astype(int)
    # Stratification preserves approximately the same class ratio in the 80/20 split.
    # random_state=42 reproduces the EDA split if the dataset order is unchanged.
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )


# Helper: Validate the requested feature count to prevent invalid selector settings.
def _check_k(X_train, k):
    if not isinstance(k, int) or not 1 <= k <= X_train.shape[1]:
        raise ValueError("k must be between 1 and the number of features")


# Helper: Reuse scaling logic and learn statistics exclusively from training data.
def _scale(X_train, X_test, scaler):
    # Fit learns the training mean/std or median/IQR; transform applies those statistics.
    train = scaler.fit_transform(X_train)
    # Do not refit on the test set: inference must use the same learned scaling.
    test = scaler.transform(X_test)
    # Return DataFrames to preserve original feature names and row indices.
    return (
        pd.DataFrame(train, columns=X_train.columns, index=X_train.index),
        pd.DataFrame(test, columns=X_test.columns, index=X_test.index),
        scaler,
    )


# 4.4 — StandardScaler
# Reason: Mean/std scaling makes features comparable; useful for Logistic Regression, KNN, SVM and PCA.
def apply_standard_scaling(X_train, X_test):
    return _scale(X_train, X_test, StandardScaler())


# 4.5 — RobustScaler
# Reason: Median/IQR is less sensitive to extreme values; it does not remove outliers.
def apply_robust_scaling(X_train, X_test):
    return _scale(X_train, X_test, RobustScaler(quantile_range=(25, 75)))


# Helper: Learn a feature mask from training data and retain the same columns in the test set.
# Keep original values because the selector only selects columns.
def _select(X_train, X_test, selector, y_train=None):
    # Unsupervised selection does not require labels; supervised selection requires y_train.
    if y_train is None:
        selector.fit(X_train)
    else:
        selector.fit(X_train, y_train)
    # Retrieve retained feature names using the Boolean support mask.
    names = X_train.columns[selector.get_support()]
    return X_train.loc[:, names].copy(), X_test.loc[:, names].copy(), selector


# 4.6.1 — Feature Selection: Filter / Wrapper / Embedded
# 4.6.2 Variance Threshold
# Reason: threshold=0 removes constant features; positive thresholds require care when units differ.
def apply_variance_threshold(X_train, X_test, threshold=0.0):
    return _select(X_train, X_test, VarianceThreshold(threshold=threshold))


# 4.6.3 Correlation-based selection (greedy, column-order strategy)
# Reason: Highly correlated features may contain redundant linear information.
def apply_correlation_selection(X_train, X_test, threshold=0.90):
    if not 0 < threshold <= 1:
        raise ValueError("Threshold must be in (0, 1]")
    # Absolute correlation detects strong positive and negative relationships.
    corr = X_train.corr().abs()
    keep, remove = [], []
    # Compare with previously retained features; results depend on column order and threshold.
    for feature in corr.columns:
        if any(corr.loc[feature, previous] > threshold for previous in keep):
            remove.append(feature)
        else:
            keep.append(feature)
    return X_train[keep].copy(), X_test[keep].copy(), remove


# 4.6.4 ANOVA F-Test
# Reason: Compare differences between target-class means relative to within-class variation.
def apply_anova_selection(X_train, X_test, y_train, k=15):
    _check_k(X_train, k)
    return _select(X_train, X_test, SelectKBest(f_classif, k=k), y_train)


# 4.6.5 Chi-Square
# Reason: Test categorical frequency association; bin continuous features for ranking.
def apply_chi_square_selection(X_train, X_test, y_train, k=15, bins=5):
    _check_k(X_train, k)
    if bins < 2:
        raise ValueError("At least two bins are required")
    results = []
    for col in X_train.columns:
        # Create training quantile bins and drop duplicate bin boundaries.
        binned = pd.qcut(X_train[col], q=bins, duplicates="drop")
        # Contingency table: observed frequencies for each bin and target class.
        table = pd.crosstab(binned, y_train)
        if table.shape[0] < 2 or table.shape[1] < 2:
            continue
        # Compare observed and expected frequencies; small expected counts can make p-values unreliable.
        score, p, dof, expected = chi2_contingency(table, correction=False)
        results.append({
            "Feature": col, "Chi-Square Score": score, "P-Value": p,
            "Degrees of Freedom": dof,
            "Min Expected Frequency": expected.min(),
        })
    if len(results) < k:
        raise ValueError("Not enough valid features for selection")
    # Rank primarily by p-value because the number of bins and degrees of freedom can vary.
    report = pd.DataFrame(results).sort_values(
        ["P-Value", "Chi-Square Score"], ascending=[True, False]
    )
    names = report["Feature"].head(k).tolist()
    report["Selected"] = report["Feature"].isin(names)
    return X_train[names].copy(), X_test[names].copy(), report


# 4.6.6 Mutual Information (continuous features)
# Reason: Mutual information detects both linear and nonlinear statistical dependencies.
def apply_mutual_information_selection(X_train, X_test, y_train, k=15):
    _check_k(X_train, k)
    score = partial(mutual_info_classif, random_state=RANDOM_STATE)
    return _select(X_train, X_test, SelectKBest(score, k=k), y_train)


# Fit the scaler separately within each inner training fold of wrapper-method CV.
def _logistic():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)),
    ])


# Stratified CV preserves class ratios approximately; the fixed seed ensures reproducibility.
def _cv(n_splits=5):
    return StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE
    )


# 4.6.7 Forward and Backward Selection
# Reason: Forward selection adds useful features, while backward selection removes less useful ones.
# Scaling is fitted inside each inner CV fold of SequentialFeatureSelector.
def apply_sequential_selection(
    X_train, X_test, y_train, k=15, direction="forward"
):
    _check_k(X_train, k)
    if k >= X_train.shape[1]:
        raise ValueError("Sequential selection requires k < number of features")
    selector = SequentialFeatureSelector(
        _logistic(), n_features_to_select=k,
        direction=direction, scoring="roc_auc", cv=_cv(3), n_jobs=1
    )
    return _select(X_train, X_test, selector, y_train)


# 4.6.8 Recursive Feature Elimination
# Reason: Recursively eliminate less important features using model coefficients.
def apply_rfe_selection(X_train, X_test, y_train, k=15):
    _check_k(X_train, k)
    selector = RFE(
        _logistic(), n_features_to_select=k, step=1,
        importance_getter="named_steps.model.coef_"
    )
    return _select(X_train, X_test, selector, y_train)


# 4.6.9 RFECV — Selects the feature count using internal CV.
# Reason: Choose the feature count from validation scores rather than a fixed k.
def apply_rfecv_selection(X_train, X_test, y_train):
    selector = RFECV(
        _logistic(), step=1, min_features_to_select=1,
        cv=_cv(3), scoring="roc_auc", n_jobs=1,
        importance_getter="named_steps.model.coef_"
    )
    return _select(X_train, X_test, selector, y_train)


# 4.6.10 Embedded selection — L1 regularization
# Reason: L1 can make coefficients zero; the threshold identifies retained features.
# L2 shrinks coefficients but normally does not make them exactly zero.
def apply_l1_selection(X_train, X_test, y_train, C=1.0):
    estimator = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            solver="liblinear", penalty="l1", C=C,
            max_iter=3000, random_state=RANDOM_STATE
        )),
    ])
    selector = SelectFromModel(
        estimator, threshold=1e-5,
        importance_getter="named_steps.model.coef_"
    )
    train, test, fitted = _select(X_train, X_test, selector, y_train)
    if train.shape[1] == 0:
        raise ValueError("L1 retained no features; adjust C using training CV")
    return train, test, fitted


# 4.6.11 Tree-based selection (impurity-based importance)
# Reason: Rank features using Random Forest split importance; correlated features may share importance.
def apply_tree_selection(X_train, X_test, y_train, threshold="median"):
    forest = RandomForestClassifier(
        n_estimators=150, random_state=RANDOM_STATE, n_jobs=1
    )
    selector = SelectFromModel(forest, threshold=threshold)
    return _select(X_train, X_test, selector, y_train)


# 4.6.12 Feature selection strategy
# Reason: Feature selection does not guarantee better accuracy. Compare against a baseline using CV.
# Compare complete pipelines, NOT arrays transformed before cross-validation.
# This is a small baseline comparison; it does not tune every demo method.
def compare_feature_strategies(X_train, y_train):
    mi_score = partial(mutual_info_classif, random_state=RANDOM_STATE)
    candidates = {
        "all_features": Pipeline([
            ("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=3000))
        ]),
        "anova_15": Pipeline([
            ("selector", SelectKBest(f_classif, k=15)),
            ("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=3000))
        ]),
        "mutual_info_15": Pipeline([
            ("selector", SelectKBest(mi_score, k=15)),
            ("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=3000))
        ]),
        "variance_threshold": Pipeline([
            ("selector", VarianceThreshold(0.0)),
            ("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=3000))
        ]),
    }
    rows = []
    # Pass raw X_train; transforming all training rows before CV can leak validation information.
    for name, pipeline in candidates.items():
        scores = cross_validate(
            pipeline, X_train, y_train, cv=_cv(),
            scoring={"roc_auc": "roc_auc", "recall": "recall", "f1": "f1"},
            n_jobs=1, error_score="raise"
        )
        rows.append({
            "Strategy": name,
            "CV ROC AUC": scores["test_roc_auc"].mean(),
            "CV Recall": scores["test_recall"].mean(),
            "CV F1": scores["test_f1"].mean(),
        })
    return pd.DataFrame(rows).sort_values("CV ROC AUC", ascending=False)


# ==================================================
# 4.7 PCA (Principal Component Analysis)
# ==================================================

def apply_pca(X_train, X_test, n_components=0.95):
    """Standardize then create principal components."""
    # Reason: PCA is variance-based; without scaling, large-unit features can dominate.
    # 0.95 means retain at least 95% of training variance, not 95% prediction accuracy.
    pca_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_components, random_state=RANDOM_STATE)),
    ])

    # Learn both the scaler and PCA component directions from training data.
    X_train_pca = pca_pipeline.fit_transform(X_train)

    # Transform test data into the same learned component space.
    X_test_pca = pca_pipeline.transform(X_test)

    return X_train_pca, X_test_pca, pca_pipeline


# ==================================================
# 4.8 SMOTE — Synthetic Minority Over-sampling
# ==================================================

def _smote_tools():
    """Lazy import so non-SMOTE experiments work without optional package."""
    # Reason: Non-SMOTE preprocessing can run even if imbalanced-learn is missing.
    try:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
    except ImportError as exc:
        raise ImportError(
            "SMOTE requires imbalanced-learn. Run: "
            "python -m pip install imbalanced-learn"
        ) from exc
    return SMOTE, ImbPipeline


def apply_smote(X_train, y_train):
    """Resample training data only; scale continuous features first."""
    SMOTE, _ = _smote_tools()

    # Reason: Create synthetic observations between neighboring minority samples.
    # In binary classification, auto increases the minority count to the majority count.
    # k_neighbors=5 requires at least six minority samples.
    smote = SMOTE(
        sampling_strategy="auto",
        random_state=RANDOM_STATE,
        k_neighbors=5,
    )

    # fit_resample operates only on training features and labels.
    # Never send X_test or y_test to SMOTE.
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    return X_resampled, y_resampled, smote


# ==================================================
# 4.9 COMPLETE MODEL PIPELINE
# ==================================================

def build_model_pipeline(
    scaler_type="standard",
    feature_selection=None,
    use_smote=False,
    class_weight=None,
):
    """Build an unfitted preprocessing + Logistic Regression pipeline."""
    # Reason: Combine preprocessing and model in one object; refit within each CV training fold.
    # Pass raw X_train, not previously scaled or resampled data.
    steps = []

    # Drop constant columns; threshold=0 on raw features is a sensible baseline.
    steps.append(("variance", VarianceThreshold(threshold=0.0)))

    # Make scaling configurable for the model and SMOTE distance calculations.
    if scaler_type == "standard":
        steps.append(("scaler", StandardScaler()))
    elif scaler_type == "robust":
        steps.append(("scaler", RobustScaler()))
    elif scaler_type != "none":
        raise ValueError("scaler_type must be standard, robust or none")

    # ANOVA selects original features; PCA creates new components.
    # These are alternative experiments, not sequential transformations.
    if feature_selection == "anova":
        steps.append(("selector", SelectKBest(f_classif, k=15)))
    elif feature_selection == "pca":
        # Scaling is recommended before PCA in this project.
        if scaler_type == "none":
            raise ValueError("Choose standard or robust scaling for PCA")
        steps.append(("pca", PCA(n_components=0.95, random_state=RANDOM_STATE)))
    elif feature_selection is not None:
        raise ValueError("feature_selection must be anova, pca or None")

    # Apply SMOTE during fit only. Imbalanced-learn Pipeline skips sampling at prediction time.
    # Unequal feature scales can distort nearest-neighbor distances.
    if use_smote:
        if scaler_type == "none":
            raise ValueError("Choose standard or robust scaling before SMOTE")
        SMOTE, ImbPipeline = _smote_tools()
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))

    # Baseline classifier; other algorithms will be compared later in train.py.
    # class_weight="balanced" is an alternative experiment to SMOTE.
    steps.append(("model", LogisticRegression(
        max_iter=3000,
        random_state=RANDOM_STATE,
        class_weight=class_weight,
    )))

    # Use sklearn Pipeline for transformers and imbalanced-learn Pipeline for samplers.
    if use_smote:
        return ImbPipeline(steps)
    return Pipeline(steps)


# ==================================================
# 4.10 STRATIFIED K-FOLD CROSS-VALIDATION
# ==================================================

def evaluate_pipeline_cv(
    pipeline,
    X_train,
    y_train,
    n_splits=5,
    n_jobs=1,
):
    """Evaluate a complete unfitted pipeline using training data only."""
    # Reason: Stratification maintains approximately the same class proportions
    # in each fold. Reusing the fixed seed makes model comparisons reproducible.
    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # Evaluate multiple metrics. Malignant is the positive class (label 1).
    # zero_division=0 handles folds with no positive predictions explicitly.
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
    }

    # Reason: Cross-validation clones the full pipeline and fits it independently
    # in each training fold. Scaling, selection and SMOTE must not be fitted on
    # the validation fold. The final holdout test set is not used here.
    # Single-worker default avoids excessive process overhead on a local PC.
    results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=n_jobs,
        error_score="raise",
    )

    # Mean indicates average validation performance; std indicates variability.
    # Average precision summarizes the precision-recall curve; it is not
    # identical to trapezoidal PR-AUC.
    summary = {}
    for metric in scoring:
        fold_scores = results[f"test_{metric}"]
        summary[metric] = float(fold_scores.mean())
        summary[f"{metric}_std"] = float(fold_scores.std())

    # Track approximate training cost as another model-selection consideration.
    summary["fit_time_mean_seconds"] = float(results["fit_time"].mean())
    return summary


def compare_model_pipelines(X_train, y_train, n_splits=5, n_jobs=1):
    """Compare preprocessing alternatives on identical training CV folds."""
    # Reason: Keep the classifier fixed while comparing preprocessing strategies.
    # Each candidate is independently fitted on the same original training data.
    experiments = {
        "Baseline": build_model_pipeline(),
        "RobustScaler": build_model_pipeline(scaler_type="robust"),
        "ANOVA": build_model_pipeline(feature_selection="anova"),
        "PCA": build_model_pipeline(feature_selection="pca"),
        "Class Weight": build_model_pipeline(class_weight="balanced"),
    }

    # SMOTE is optional only if the dependency is not installed.
    # If installed, include it in the same fold-safe comparison.
    try:
        experiments["SMOTE"] = build_model_pipeline(use_smote=True)
    except ImportError as exc:
        print("SMOTE CV experiment skipped:", exc)

    rows = []
    for name, pipeline in experiments.items():
        print(f"Evaluating pipeline: {name}")
        summary = evaluate_pipeline_cv(
            pipeline, X_train, y_train,
            n_splits=n_splits, n_jobs=n_jobs,
        )
        summary["Pipeline"] = name
        rows.append(summary)

    # Initial ranking prioritizes malignant-class recall, using average
    # precision and F1 as tie-breakers. Review precision and error trade-offs
    # before selecting a model; recall alone is not a final decision rule.
    report = pd.DataFrame(rows).set_index("Pipeline")
    return report.sort_values(
        ["recall", "average_precision", "f1"], ascending=False
    )


# Report: Save feature scores and selection masks to make experiments traceable.
def _score_report(X_train, selector, name, score_col, include_p=False):
    report = pd.DataFrame({
        "Feature": X_train.columns,
        score_col: selector.scores_,
        "Selected": selector.get_support()
    })
    if include_p:
        report["P-Value"] = selector.pvalues_
    report = report.sort_values(score_col, ascending=False)
    report.to_csv(PROJECT_ROOT / "data" / name, index=False)
    return report


# Helper: Display shapes and selected feature names to verify the output.
def _show_selection(name, train, test):
    print(f"\n===== {name} =====")
    print("Training Shape:", train.shape, "| Testing Shape:", test.shape)
    print("Selected Features:", train.columns.tolist())


# Main execution: educational demonstrations, no final test metrics.
def main(full=False):
    # 4.1–4.3: Load, validate and split the CSV; never use test labels for model tuning.
    df = load_dataset()
    print("Dataset Shape:", df.shape)
    validate_dataset(df)
    X_train, X_test, y_train, y_test = split_dataset(df)
    print("Train/Test:", X_train.shape, X_test.shape)
    print("Training Class Distribution:\n", y_train.value_counts())
    print("Testing Class Distribution:\n", y_test.value_counts())

    # 4.4: StandardScaler demo; verify mean approximately 0 and std approximately 1 on training only.
    train_std, test_std, _ = apply_standard_scaling(X_train, X_test)
    print("\n===== STANDARD SCALING =====")
    print("Training means:\n", train_std.mean().round(4))
    print("Training std:\n", train_std.std(ddof=0).round(4))

    # 4.5: RobustScaler alternative; verify median approximately 0 and nonzero IQR approximately 1.
    train_robust, test_robust, _ = apply_robust_scaling(X_train, X_test)
    print("\n===== ROBUST SCALING =====")
    print("Training medians:\n", train_robust.median().round(4))
    print("Training IQR:\n", (
        train_robust.quantile(.75) - train_robust.quantile(.25)
    ).round(4))

    # 4.6: Independent experiments on raw data; do not stack their outputs.
    a, b, vt = apply_variance_threshold(X_train, X_test)
    _show_selection("VARIANCE THRESHOLD", a, b)

    # 4.6.3: List highly correlated features.
    a, b, removed = apply_correlation_selection(X_train, X_test)
    _show_selection("CORRELATION", a, b)
    print("Removed Features:", removed)

    # 4.6.4: Top ANOVA features and F-score/p-value report.
    a, b, anova = apply_anova_selection(X_train, X_test, y_train)
    _show_selection("ANOVA", a, b)
    _score_report(X_train, anova, "anova_feature_selection.csv", "F-Score", True)

    # 4.6.5: Bin only for scoring; retain the original numerical values.
    a, b, chi_report = apply_chi_square_selection(X_train, X_test, y_train)
    _show_selection("CHI-SQUARE", a, b)
    chi_report.to_csv(PROJECT_ROOT / "data" / "chi_square_feature_selection.csv", index=False)

    # 4.6.6: Rank and select top features by mutual information.
    a, b, mi = apply_mutual_information_selection(X_train, X_test, y_train)
    _show_selection("MUTUAL INFORMATION", a, b)
    _score_report(X_train, mi, "mi_feature_selection.csv", "MI Score")

    # 4.6.8: Demonstrate RFE.
    a, b, _ = apply_rfe_selection(X_train, X_test, y_train)
    _show_selection("RFE", a, b)

    # 4.6.10: Demonstrate L1 embedded selection.
    a, b, _ = apply_l1_selection(X_train, X_test, y_train)
    _show_selection("L1 EMBEDDED", a, b)

    # 4.6.11: Demonstrate Random Forest-based feature importance.
    a, b, _ = apply_tree_selection(X_train, X_test, y_train)
    _show_selection("TREE-BASED", a, b)

    # These nested-CV wrapper experiments are slower and optional.
    if full:
        for direction in ("forward", "backward"):
            a, b, _ = apply_sequential_selection(
                X_train, X_test, y_train, direction=direction
            )
            _show_selection(direction.upper() + " SELECTION", a, b)
        a, b, rfecv = apply_rfecv_selection(X_train, X_test, y_train)
        _show_selection("RFECV", a, b)
        print("RFECV selected feature count:", rfecv.n_features_)

    print("\n===== TRAINING-ONLY CV STRATEGY COMPARISON =====")
    report = compare_feature_strategies(X_train, y_train)
    print(report.round(4).to_string(index=False))
    report.to_csv(PROJECT_ROOT / "data" / "feature_strategy_cv.csv", index=False)
    # 4.7 PCA demonstration — independently fit on raw training features.
    print("\n===== PCA ANALYSIS =====")
    X_train_pca, X_test_pca, pca_pipeline = apply_pca(X_train, X_test)
    pca = pca_pipeline.named_steps["pca"]
    print("Original Features:", X_train.shape[1])
    print("PCA Components:", pca.n_components_)
    print("PCA Shapes:", X_train_pca.shape, X_test_pca.shape)
    print("Explained Variance (%):", round(
        pca.explained_variance_ratio_.sum() * 100, 2
    ))

    # 4.8 SMOTE demonstration: reuse training-only scaled features.
    # Keep test data and labels unchanged; do not pass pre-resampled data into final CV.
    print("\n===== SMOTE ANALYSIS =====")
    print("Before SMOTE:", y_train.value_counts().to_dict())
    try:
        X_train_smote, y_train_smote, _ = apply_smote(train_std, y_train)
        print("After SMOTE:", y_train_smote.value_counts().to_dict())
        print("Resampled Training Shape:", X_train_smote.shape)
    except ImportError as exc:
        print("SMOTE demo skipped:", exc)
    print("Testing Shape (unchanged):", X_test.shape)

    # 4.9 Demonstrate fitting one complete pipeline on raw training data.
    # Do not calculate final test scores yet; compare pipelines with CV in Step 4.10.
    print("\n===== ML PIPELINE =====")
    pipeline = build_model_pipeline(
        scaler_type="standard",
        feature_selection="anova",
        use_smote=False,
    )
    for name, component in pipeline.steps:
        print(name, ":", component)
    pipeline.fit(X_train, y_train)
    print("Pipeline Training Completed")

    # 4.10 Final preprocessing experiment comparison: training-only CV.
    print("\n===== PIPELINE CV COMPARISON =====")
    cv_report = compare_model_pipelines(X_train, y_train)

    # Display a compact report and save all means, standard deviations and timing.
    key_metrics = [
        "accuracy", "precision", "recall", "f1", "roc_auc",
        "average_precision",
    ]
    print(cv_report[key_metrics].round(4).to_string())
    report_path = PROJECT_ROOT / "data" / "pipeline_cv_comparison.csv"
    cv_report.to_csv(report_path)
    print("Pipeline CV report saved:", report_path)

    # No final holdout performance or production model is saved at this stage.
    # Model training, tuning and final evaluation happen in subsequent lessons.
    print("\n===== PREPROCESSING DEMO COMPLETED =====")


# Entry point: Importing this module from train.py does not execute the demonstrations.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Run slower wrapper methods")
    args = parser.parse_args()
    main(full=args.full)
