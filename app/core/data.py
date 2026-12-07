"""Loading, cleaning and profiling, mirroring the original notebook."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pandas as pd

LABEL_COLUMN = "Label"
BENIGN_LABEL = "BENIGN"

KEY_FEATURES: list[str] = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Mean",
    "Packet Length Mean",
    "SYN Flag Count",
    "ACK Flag Count",
    "PSH Flag Count",
    "Down/Up Ratio",
    "Average Packet Size",
    "Idle Mean",
]

SUPPORTED_SUFFIXES = {".csv", ".tsv", ".txt", ".xlsx", ".xls", ".json", ".parquet"}


def strip_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(column).strip() for column in df.columns]
    return df


def find_label_column(columns: list[str]) -> str | None:
    normalised = {str(column).strip().lower(): str(column).strip() for column in columns}
    for candidate in ("label", "class", "target", "attack", "attack_type"):
        if candidate in normalised:
            return normalised[candidate]
    for key, original in normalised.items():
        if "label" in key or key.endswith("_class"):
            return original
    return None


def _normalise_labels(series: pd.Series) -> pd.Series:
    labels = series.astype("string").str.strip()
    labels = labels.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    if labels.dropna().isin(["0", "1"]).all() and labels.notna().any():
        labels = labels.map({"0": BENIGN_LABEL, "1": "ATTACK"})
    return labels


def read_table(source: str | Path | bytes | BinaryIO, filename: str | None = None) -> pd.DataFrame:
    suffix = ""
    if filename:
        suffix = Path(filename).suffix.lower()
    elif isinstance(source, (str, Path)):
        suffix = Path(source).suffix.lower()

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        if suffix in {".tsv", ".txt"}:
            return pd.read_csv(path, sep="\t", low_memory=False)
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(path)
        if suffix == ".json":
            return pd.read_json(path)
        if suffix == ".parquet":
            return pd.read_parquet(path)
        return pd.read_csv(path, low_memory=False)

    buffer: bytes | BinaryIO = io.BytesIO(source) if isinstance(source, bytes) else source
    if suffix in {".tsv", ".txt"}:
        return pd.read_csv(buffer, sep="\t", low_memory=False)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(buffer)
    if suffix == ".json":
        return pd.read_json(buffer)
    if suffix == ".parquet":
        return pd.read_parquet(buffer)
    return pd.read_csv(buffer, low_memory=False)


def clean_dataframe(
    df: pd.DataFrame,
    *,
    max_rows: int | None = None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Strip, coerce, drop constants/infinities/NaNs — the notebook pipeline."""

    if df.empty:
        raise ValueError("The dataset is empty.")

    rows_in, columns_in = int(df.shape[0]), int(df.shape[1])
    df = strip_columns(df)

    # A CSV (or a hand-built frame) can repeat a header once whitespace is
    # stripped. Keeping both would make ``df[column]`` return a DataFrame
    # instead of a Series, so keep the first occurrence.
    duplicate_columns = df.columns[df.columns.duplicated()].tolist()
    if duplicate_columns:
        df = df.loc[:, ~df.columns.duplicated()]

    unnamed = [c for c in df.columns if str(c).startswith("Unnamed:")]
    if unnamed:
        df = df.drop(columns=unnamed, errors="ignore")

    label_column = find_label_column(list(df.columns))
    if label_column is None:
        raise ValueError(
            "No label column found. Add a column named 'Label' (or 'Class'/'Target') "
            "containing BENIGN and attack labels."
        )
    if label_column != LABEL_COLUMN:
        df = df.rename(columns={label_column: LABEL_COLUMN})

    missing_cells = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    dropped_non_numeric: list[str] = []
    for column in [c for c in df.columns if c != LABEL_COLUMN]:
        converted = pd.to_numeric(df[column], errors="coerce")
        if converted.notna().sum() == 0:
            dropped_non_numeric.append(column)
            df = df.drop(columns=[column])
        else:
            df[column] = converted

    df[LABEL_COLUMN] = _normalise_labels(df[LABEL_COLUMN])
    df = df.dropna(subset=[LABEL_COLUMN])
    df = df[df[LABEL_COLUMN].astype(str).str.len() > 0]

    features = [c for c in df.columns if c != LABEL_COLUMN]
    if not features:
        raise ValueError("No numeric feature columns remain after cleaning.")

    infinite_cells = int(np.isinf(df[features].to_numpy(dtype=float)).sum())
    df[features] = df[features].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=features + [LABEL_COLUMN])

    constant_columns = [
        column for column in features if df[column].nunique(dropna=True) <= 1
    ]
    if constant_columns:
        df = df.drop(columns=constant_columns)

    sampled = False
    if max_rows is not None and len(df) > max_rows:
        sampled = True
        if df[LABEL_COLUMN].nunique() > 1 and df[LABEL_COLUMN].value_counts().min() >= 2:
            parts = [
                part.sample(
                    n=max(2, int(round(max_rows * len(part) / len(df)))),
                    random_state=random_state,
                )
                for _, part in df.groupby(LABEL_COLUMN, group_keys=False)
            ]
            df = pd.concat(parts, ignore_index=True)
            if len(df) > max_rows:
                df = df.sample(n=max_rows, random_state=random_state).reset_index(drop=True)
        else:
            df = df.sample(n=max_rows, random_state=random_state).reset_index(drop=True)

    if df.empty:
        raise ValueError("No rows remain after cleaning.")

    df = df.reset_index(drop=True)
    class_counts = {str(k): int(v) for k, v in df[LABEL_COLUMN].value_counts().items()}
    report = {
        "rows_in": rows_in,
        "rows_out": int(df.shape[0]),
        "rows_dropped": rows_in - int(df.shape[0]),
        "columns_in": columns_in,
        "columns_out": int(df.shape[1]),
        "missing_cells": missing_cells,
        "infinite_cells": infinite_cells,
        "duplicate_rows": duplicate_rows,
        "dropped_constant_columns": constant_columns,
        "dropped_non_numeric_columns": dropped_non_numeric,
        "dropped_unnamed_columns": unnamed,
        "dropped_duplicate_columns": [str(c) for c in duplicate_columns],
        "sampled": sampled,
        "max_rows": max_rows,
        "label_column": LABEL_COLUMN,
        "classes": class_counts,
    }
    return df, report


def _safe_number(value: Any) -> float | int | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) or math.isinf(number) else number


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return _safe_number(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float):
        return _safe_number(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def profile_dataframe(
    df: pd.DataFrame,
    cleaning: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cleaning = cleaning or {}
    features = [c for c in df.columns if c != LABEL_COLUMN]
    class_counts = {str(k): int(v) for k, v in df[LABEL_COLUMN].value_counts().items()}
    total = max(len(df), 1)
    attack_count = sum(v for k, v in class_counts.items() if k != BENIGN_LABEL)
    attack_rate = attack_count / total

    numeric = df[features].apply(pd.to_numeric, errors="coerce")
    stats: dict[str, dict[str, Any]] = {}
    for column in features:
        series = numeric[column].dropna()
        if series.empty:
            continue
        stats[column] = {
            "mean": _safe_number(series.mean()),
            "std": _safe_number(series.std()),
            "min": _safe_number(series.min()),
            "q25": _safe_number(series.quantile(0.25)),
            "median": _safe_number(series.median()),
            "q75": _safe_number(series.quantile(0.75)),
            "max": _safe_number(series.max()),
        }

    top_by_variance = (
        numeric.var(numeric_only=True).dropna().sort_values(ascending=False).head(15).index.tolist()
    )
    correlation: dict[str, Any] = {"columns": top_by_variance, "matrix": []}
    if len(top_by_variance) > 1:
        matrix = numeric[top_by_variance].corr().fillna(0).round(4)
        correlation["matrix"] = matrix.to_numpy().tolist()

    missing = {
        column: int(df[column].isna().sum())
        for column in df.columns
        if int(df[column].isna().sum()) > 0
    }
    duplicate_rows = int(df.duplicated().sum())
    missing_pct = 100 * sum(missing.values()) / max(int(df.size), 1)
    duplicate_pct = 100 * duplicate_rows / total
    minority_share = min(class_counts.values()) / total if class_counts else 0
    quality_score = max(
        0.0,
        min(100.0, 100 - missing_pct * 2 - duplicate_pct - min(20.0, abs(0.5 - minority_share) * 40)),
    )

    notes: list[str] = []
    if missing_pct > 0:
        notes.append(f"{missing_pct:.2f}% of cells are missing.")
    if duplicate_pct > 0:
        notes.append(f"{duplicate_pct:.2f}% of rows are exact duplicates.")
    if minority_share < 0.1:
        notes.append(f"Class imbalance: minority class is {minority_share * 100:.2f}% of rows.")
    if not notes:
        notes.append("No major quality issues detected.")

    columns = [
        {
            "name": column,
            "dtype": str(df[column].dtype),
            "missing": int(df[column].isna().sum()),
            "unique": int(df[column].nunique(dropna=True)),
        }
        for column in df.columns
    ]

    return json_safe(
        {
            "rows": int(len(df)),
            "column_count": int(df.shape[1]),
            "feature_count": len(features),
            "class_counts": class_counts,
            "attack_types": [k for k in class_counts if k != BENIGN_LABEL],
            "attack_count": attack_count,
            "benign_count": class_counts.get(BENIGN_LABEL, 0),
            "attack_rate": round(attack_rate, 6),
            "missing": missing,
            "missing_cells": int(sum(missing.values())),
            "duplicate_rows": duplicate_rows,
            "quality_score": round(quality_score, 1),
            "quality_notes": notes,
            "summary": stats,
            "feature_stats": {
                c: {
                    "median": stats.get(c, {}).get("median"),
                    "std": stats.get(c, {}).get("std"),
                    "min": stats.get(c, {}).get("min"),
                    "max": stats.get(c, {}).get("max"),
                }
                for c in features
            },
            "correlation": correlation,
            "columns": columns,
            "sample": json_safe(df.head(8).to_dict(orient="records")),
            "cleaning": cleaning,
            "key_features": [f for f in KEY_FEATURES if f in features],
        }
    )
