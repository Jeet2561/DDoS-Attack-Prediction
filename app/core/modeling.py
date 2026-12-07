"""Training, evaluation, persistence and inference."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from app.core.data import BENIGN_LABEL, LABEL_COLUMN, json_safe
from app.core.features import (
    Preprocessor,
    decode_labels,
    fit_preprocessor,
    prepare_records,
    transform_features,
)


@dataclass
class TrainConfig:
    test_size: float = 0.2
    n_estimators: int = 100
    max_depth: int | None = 18
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    class_weight: str | None = None
    random_state: int = 42
    sample_limit: int | None = None
    stratify: bool = True


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _stratified_sample(df: pd.DataFrame, limit: int, random_state: int) -> pd.DataFrame:
    if len(df) <= limit:
        return df
    if df[LABEL_COLUMN].nunique() > 1 and df[LABEL_COLUMN].value_counts().min() >= 2:
        parts = []
        for _, part in df.groupby(LABEL_COLUMN, group_keys=False):
            take = max(2, int(round(limit * len(part) / len(df))))
            parts.append(part.sample(n=min(take, len(part)), random_state=random_state))
        sampled = pd.concat(parts, ignore_index=True)
        if len(sampled) > limit:
            sampled = sampled.sample(n=limit, random_state=random_state)
        return sampled.reset_index(drop=True)
    return df.sample(n=limit, random_state=random_state).reset_index(drop=True)


def _downsample(x: list[float], y: list[float], limit: int = 160) -> tuple[list[float], list[float]]:
    if len(x) <= limit:
        return [round(float(v), 6) for v in x], [round(float(v), 6) for v in y]
    indices = np.linspace(0, len(x) - 1, limit).astype(int)
    return (
        [round(float(x[i]), 6) for i in indices],
        [round(float(y[i]), 6) for i in indices],
    )


def compute_metrics(
    y_train: pd.Series,
    y_test: pd.Series,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
    classes: list[str],
    feature_names: list[str],
    importances: np.ndarray,
) -> dict[str, Any]:
    labels = [str(item) for item in classes]
    binary = len(labels) == 2
    positive = None
    if binary:
        positive = labels[1] if labels[0] == BENIGN_LABEL else labels[0]

    kwargs: dict[str, Any] = {
        "average": "binary" if binary else "macro",
        "zero_division": 0,
    }
    if positive is not None:
        kwargs["pos_label"] = positive

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, **kwargs)),
        "recall": float(recall_score(y_test, y_pred, **kwargs)),
        "f1": float(f1_score(y_test, y_pred, **kwargs)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "mcc": float(matthews_corrcoef(y_test, y_pred)),
        "binary": binary,
        "positive_label": positive,
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "feature_count": len(feature_names),
        "class_count": len(labels),
        "train_class_counts": {str(k): int(v) for k, v in y_train.value_counts().items()},
        "test_class_counts": {str(k): int(v) for k, v in y_test.value_counts().items()},
    }

    matrix = confusion_matrix(y_test, y_pred, labels=labels)
    metrics["confusion_matrix"] = matrix.astype(int).tolist()
    metrics["confusion_labels"] = labels

    report = classification_report(
        y_test, y_pred, labels=labels, target_names=labels, output_dict=True, zero_division=0
    )
    metrics["classification_report"] = json_safe(report)
    metrics["per_class"] = [
        {
            "label": label,
            "precision": float(report.get(label, {}).get("precision", 0.0)),
            "recall": float(report.get(label, {}).get("recall", 0.0)),
            "f1": float(report.get(label, {}).get("f1-score", 0.0)),
            "support": int(report.get(label, {}).get("support", 0)),
        }
        for label in labels
    ]

    roc_auc: float | None = None
    roc_points = None
    pr_points = None
    if binary and probabilities.ndim == 2 and positive is not None:
        scores = probabilities[:, labels.index(positive)]
        y_attack = (y_test.astype(str) != BENIGN_LABEL).astype(int)
        try:
            roc_auc = float(roc_auc_score(y_attack, scores))
            fpr, tpr, _ = roc_curve(y_attack, scores)
            roc_points = {"fpr": _downsample(fpr.tolist(), tpr.tolist())[0],
                          "tpr": _downsample(fpr.tolist(), tpr.tolist())[1],
                          "auc": round(roc_auc, 6)}
            precision_curve, recall_curve, _ = precision_recall_curve(y_attack, scores)
            recall_values, precision_values = _downsample(
                recall_curve.tolist(), precision_curve.tolist()
            )
            pr_points = {"recall": recall_values, "precision": precision_values}
        except ValueError:
            roc_auc = None

    metrics["roc_auc"] = roc_auc
    metrics["roc_curve"] = roc_points
    metrics["pr_curve"] = pr_points

    importance_rows = [
        {"feature": feature, "importance": float(importance)}
        for feature, importance in zip(feature_names, importances, strict=False)
    ]
    importance_rows.sort(key=lambda row: row["importance"], reverse=True)
    metrics["feature_importance"] = importance_rows
    metrics["top_features"] = importance_rows[:10]
    return json_safe(metrics)


def train_and_save(
    df: pd.DataFrame,
    config: TrainConfig,
    models_dir: Path,
    dataset_meta: dict[str, Any],
    *,
    name: str | None = None,
) -> dict[str, Any]:
    if LABEL_COLUMN not in df.columns:
        raise ValueError("The dataset has no Label column.")

    started = time.perf_counter()
    frame = df.copy()
    features = [column for column in frame.columns if column != LABEL_COLUMN]
    frame[features] = frame[features].replace([np.inf, -np.inf], np.nan)
    frame = frame.dropna(subset=features + [LABEL_COLUMN]).reset_index(drop=True)
    if frame.empty:
        raise ValueError("No usable rows remain for training.")

    if config.sample_limit and len(frame) > config.sample_limit:
        frame = _stratified_sample(frame, config.sample_limit, config.random_state)

    constant = [column for column in features if frame[column].nunique(dropna=True) <= 1]
    if constant:
        frame = frame.drop(columns=constant)
        features = [column for column in features if column not in constant]

    X = frame[features]
    y = frame[LABEL_COLUMN].astype(str)
    if y.nunique() < 2:
        raise ValueError(
            "Training needs at least two classes. This dataset contains only "
            f"{y.iloc[0]!r}."
        )
    if len(frame) < 30:
        raise ValueError("At least 30 rows are required to train a model.")

    stratify = y if config.stratify and y.value_counts().min() >= 2 else None
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=config.test_size, random_state=config.random_state, stratify=stratify
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=config.test_size, random_state=config.random_state
        )

    preprocessor = fit_preprocessor(X_train, y_train)
    X_train_scaled = transform_features(X_train, preprocessor)
    X_test_scaled = transform_features(X_test, preprocessor)

    model = RandomForestClassifier(
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        min_samples_split=config.min_samples_split,
        min_samples_leaf=config.min_samples_leaf,
        class_weight=config.class_weight,
        random_state=config.random_state,
        n_jobs=2,
    )
    model.fit(X_train_scaled, preprocessor.label_encoder.transform(y_train))

    y_pred = decode_labels(model.predict(X_test_scaled), preprocessor)
    probabilities = model.predict_proba(X_test_scaled)
    importances = getattr(model, "feature_importances_", np.zeros(len(features)))

    metrics = compute_metrics(
        y_train, y_test, y_pred, probabilities, preprocessor.classes, features, importances
    )
    training_seconds = round(time.perf_counter() - started, 2)

    model_id = uuid.uuid4().hex[:12]
    model_dir = models_dir / model_id
    model_dir.mkdir(parents=True, exist_ok=False)

    test_sample = X_test.copy()
    test_sample[LABEL_COLUMN] = y_test.to_numpy()
    if len(test_sample) > 1000:
        test_sample = test_sample.sample(n=1000, random_state=config.random_state)
    test_sample.reset_index(drop=True).to_csv(model_dir / "test_sample.csv", index=False)

    artifact = {
        "model": model,
        "preprocessor": preprocessor,
        "feature_names": features,
        "classes": preprocessor.classes,
        "dataset_id": dataset_meta.get("id"),
        "dataset_name": dataset_meta.get("name"),
        "created_at": _utc_now(),
    }
    joblib.dump(artifact, model_dir / "model.joblib", compress=3)

    display_name = name or f"{dataset_meta.get('name', 'Dataset')} · Random Forest"
    meta: dict[str, Any] = {
        "id": model_id,
        "name": display_name,
        "algorithm": "RandomForestClassifier",
        "created_at": artifact["created_at"],
        "dataset_id": dataset_meta.get("id"),
        "dataset_name": dataset_meta.get("name"),
        "rows_used": int(len(frame)),
        "feature_count": int(len(features)),
        "classes": preprocessor.classes,
        "benign_label": preprocessor.benign_label,
        "positive_label": metrics.get("positive_label"),
        "config": asdict(config),
        "training_seconds": training_seconds,
        "metrics": metrics,
        "summary": {
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "roc_auc": metrics.get("roc_auc"),
            "balanced_accuracy": metrics["balanced_accuracy"],
            "test_size": metrics["test_size"],
        },
        "top_features": metrics["top_features"],
        "feature_names": features,
    }

    (model_dir / "meta.json").write_text(json.dumps(json_safe(meta), indent=2), encoding="utf-8")
    (model_dir / "metrics.json").write_text(
        json.dumps(json_safe(metrics), indent=2), encoding="utf-8"
    )

    from app.core.reporting import build_model_report

    (model_dir / "report.md").write_text(
        build_model_report(meta, dataset_meta), encoding="utf-8"
    )
    return json_safe(meta)


def load_artifact(models_dir: Path, model_id: str) -> dict[str, Any]:
    path = models_dir / model_id / "model.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Model {model_id} not found.")
    return joblib.load(path)


def model_feature_payload(artifact: dict[str, Any], key_features: list[str]) -> dict[str, Any]:
    preprocessor: Preprocessor = artifact["preprocessor"]
    importances = getattr(
        artifact["model"], "feature_importances_", np.zeros(len(preprocessor.feature_names))
    )
    importance_rows = sorted(
        (
            {"feature": feature, "importance": float(importance)}
            for feature, importance in zip(
                preprocessor.feature_names, importances, strict=False
            )
        ),
        key=lambda row: row["importance"],
        reverse=True,
    )
    return json_safe(
        {
            "feature_names": preprocessor.feature_names,
            "classes": preprocessor.classes,
            "benign_label": preprocessor.benign_label,
            "medians": preprocessor.medians,
            "stds": preprocessor.stds,
            "feature_importance": importance_rows,
            "key_features": [f for f in key_features if f in preprocessor.feature_names],
            "dataset_id": artifact.get("dataset_id"),
            "dataset_name": artifact.get("dataset_name"),
            "created_at": artifact.get("created_at"),
        }
    )


def _risk(predicted: str, attack_probability: float) -> str:
    if predicted == BENIGN_LABEL:
        return "Elevated" if attack_probability >= 0.35 else "Low"
    if attack_probability >= 0.9:
        return "Critical"
    if attack_probability >= 0.75:
        return "High"
    if attack_probability >= 0.55:
        return "Medium"
    return "Low"


def predict_records(
    artifact: dict[str, Any],
    records: list[dict[str, Any]] | pd.DataFrame,
    *,
    explain: bool = True,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    preprocessor: Preprocessor = artifact["preprocessor"]
    model: RandomForestClassifier = artifact["model"]
    classes = [str(item) for item in artifact.get("classes", preprocessor.classes)]

    frame, missing_features, actual_labels = prepare_records(records, preprocessor)
    scaled = transform_features(frame, preprocessor)
    predicted_labels = decode_labels(model.predict(scaled), preprocessor)
    probabilities = model.predict_proba(scaled)

    importances = getattr(
        model, "feature_importances_", np.zeros(len(preprocessor.feature_names))
    )
    benign_index = classes.index(BENIGN_LABEL) if BENIGN_LABEL in classes else None

    results: list[dict[str, Any]] = []
    for position, (predicted, row, actual) in enumerate(
        zip(predicted_labels, probabilities, actual_labels, strict=False)
    ):
        row = np.asarray(row, dtype=float)
        confidence = float(np.max(row))
        attack_probability = (
            float(1.0 - row[benign_index]) if benign_index is not None else float(np.max(row))
        )

        explanation: list[dict[str, Any]] = []
        if explain:
            contributions = []
            for index, feature in enumerate(preprocessor.feature_names):
                value = float(frame.iloc[position][feature])
                median = float(preprocessor.medians.get(feature, 0.0))
                std = float(preprocessor.stds.get(feature, 1.0)) or 1.0
                z_score = (value - median) / std
                contributions.append(
                    {
                        "feature": feature,
                        "value": round(value, 6),
                        "median": round(median, 6),
                        "z_score": round(z_score, 4),
                        "importance": round(float(importances[index]), 6),
                        "contribution": round(float(importances[index]) * abs(z_score), 6),
                        "direction": "above normal" if z_score >= 0 else "below normal",
                    }
                )
            contributions.sort(key=lambda item: item["contribution"], reverse=True)
            explanation = contributions[:top_k]

        results.append(
            json_safe(
                {
                    "predicted": predicted,
                    "is_attack": predicted != BENIGN_LABEL,
                    "confidence": round(confidence, 6),
                    "attack_probability": round(attack_probability, 6),
                    "risk": _risk(predicted, attack_probability),
                    "probabilities": {
                        label: round(float(prob), 6)
                        for label, prob in zip(classes, row, strict=False)
                    },
                    "actual": actual,
                    "explanation": explanation,
                    "missing_features": missing_features,
                }
            )
        )
    return results


def evaluate_predictions(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    labelled = [row for row in results if row.get("actual")]
    if not labelled:
        return None
    actual = [str(row["actual"]) for row in labelled]
    predicted = [str(row["predicted"]) for row in labelled]
    actual_attack = [label != BENIGN_LABEL for label in actual]
    predicted_attack = [label != BENIGN_LABEL for label in predicted]
    matrix = confusion_matrix(actual_attack, predicted_attack, labels=[False, True])
    return json_safe(
        {
            "labelled_rows": len(labelled),
            "accuracy": float(accuracy_score(actual, predicted)),
            "precision": float(precision_score(actual_attack, predicted_attack, zero_division=0)),
            "recall": float(recall_score(actual_attack, predicted_attack, zero_division=0)),
            "f1": float(f1_score(actual_attack, predicted_attack, zero_division=0)),
            "confusion_matrix": matrix.astype(int).tolist(),
            "confusion_labels": ["BENIGN", "ATTACK"],
        }
    )
