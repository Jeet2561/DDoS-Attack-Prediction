"""Label encoding, scaling and input alignment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from app.core.data import BENIGN_LABEL, LABEL_COLUMN, strip_columns


@dataclass
class Preprocessor:
    feature_names: list[str]
    scaler: StandardScaler
    label_encoder: LabelEncoder
    medians: dict[str, float]
    stds: dict[str, float]
    classes: list[str] = field(default_factory=list)
    benign_label: str | None = None

    def __post_init__(self) -> None:
        if not self.classes:
            self.classes = [str(item) for item in self.label_encoder.classes_]
        if self.benign_label is None:
            self.benign_label = BENIGN_LABEL if BENIGN_LABEL in self.classes else None


def fit_preprocessor(X_train: pd.DataFrame, y_train: pd.Series) -> Preprocessor:
    features = [str(column) for column in X_train.columns]
    medians = X_train.median(numeric_only=True).fillna(0.0)
    stds = X_train.std(numeric_only=True).replace(0, 1.0).fillna(1.0)

    scaler = StandardScaler()
    scaler.fit(X_train[features])

    encoder = LabelEncoder()
    encoder.fit(y_train.astype(str))

    return Preprocessor(
        feature_names=features,
        scaler=scaler,
        label_encoder=encoder,
        medians={name: float(medians[name]) for name in features},
        stds={name: float(stds[name]) for name in features},
        classes=[str(item) for item in encoder.classes_],
    )


def prepare_records(
    records: list[dict[str, Any]] | pd.DataFrame,
    preprocessor: Preprocessor,
) -> tuple[pd.DataFrame, list[str], list[str | None]]:
    """Align arbitrary records to the training feature order."""

    if isinstance(records, pd.DataFrame):
        frame = strip_columns(records.copy())
    else:
        frame = pd.DataFrame(records)
        if frame.empty:
            raise ValueError("No records supplied.")
        frame = strip_columns(frame)

    actual_labels: list[str | None] = [None] * len(frame)
    if LABEL_COLUMN in frame.columns:
        actual_labels = [
            str(value) if pd.notna(value) else None for value in frame[LABEL_COLUMN]
        ]
        frame = frame.drop(columns=[LABEL_COLUMN])

    missing_features: list[str] = []
    aligned = pd.DataFrame(index=frame.index)
    for feature in preprocessor.feature_names:
        if feature in frame.columns:
            aligned[feature] = pd.to_numeric(frame[feature], errors="coerce")
        else:
            aligned[feature] = np.nan
            missing_features.append(feature)

    for feature in preprocessor.feature_names:
        median = preprocessor.medians.get(feature, 0.0)
        aligned[feature] = (
            aligned[feature].replace([np.inf, -np.inf], np.nan).fillna(median)
        )
    return aligned, missing_features, actual_labels


def transform_features(frame: pd.DataFrame, preprocessor: Preprocessor) -> np.ndarray:
    return preprocessor.scaler.transform(frame[preprocessor.feature_names])


def encode_labels(labels: pd.Series | list[str], preprocessor: Preprocessor) -> np.ndarray:
    return preprocessor.label_encoder.transform(pd.Series(labels).astype(str))


def decode_labels(encoded: np.ndarray, preprocessor: Preprocessor) -> list[str]:
    return [str(item) for item in preprocessor.label_encoder.inverse_transform(encoded)]
