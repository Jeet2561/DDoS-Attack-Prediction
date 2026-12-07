from __future__ import annotations

import pandas as pd

from app.core.data import clean_dataframe, find_label_column, profile_dataframe
from app.core.synthetic import FEATURE_NAMES, generate_demo_dataset


def test_synthetic_dataset_shape() -> None:
    frame = generate_demo_dataset(rows=400, attack_fraction=0.2, seed=1)
    assert len(frame) == 400
    assert list(frame.columns) == FEATURE_NAMES + ["Label"]
    assert set(frame["Label"].unique()) == {"BENIGN", "DDoS"}


def test_clean_dataframe_handles_messy_input() -> None:
    frame = generate_demo_dataset(rows=200, attack_fraction=0.2, seed=2)
    frame.columns = [f" {column} " for column in frame.columns]
    frame["Unnamed: 0"] = range(len(frame))
    frame["constant"] = 1
    frame["text"] = "note"
    frame.loc[0, f" {FEATURE_NAMES[1]} "] = float("inf")
    cleaned, report = clean_dataframe(frame, max_rows=150)
    assert len(cleaned) <= 150
    assert "Label" in cleaned.columns
    assert "constant" not in cleaned.columns
    assert "text" not in cleaned.columns
    assert "Unnamed: 0" not in cleaned.columns
    assert report["dropped_constant_columns"]
    assert report["infinite_cells"] >= 1


def test_clean_dataframe_drops_duplicate_headers() -> None:
    frame = generate_demo_dataset(rows=400, attack_fraction=0.2, seed=5)
    frame.columns = [f" {column} " for column in frame.columns]
    # Simulate a padded header colliding with an unpadded one after stripping.
    frame["Flow Duration"] = frame[" Flow Duration "]
    cleaned, report = clean_dataframe(frame)
    assert list(cleaned.columns).count("Flow Duration") == 1
    assert "Flow Duration" in report["dropped_duplicate_columns"]
    assert len(cleaned) == 400


def test_profile_contract() -> None:
    frame = generate_demo_dataset(rows=300, attack_fraction=0.25, seed=3)
    cleaned, report = clean_dataframe(frame)
    profile = profile_dataframe(cleaned, report)
    assert profile["rows"] == len(cleaned)
    assert profile["feature_count"] == len(cleaned.columns) - 1
    assert 0.0 <= profile["attack_rate"] <= 1.0
    assert 0.0 <= profile["quality_score"] <= 100
    assert profile["columns"]
    assert profile["summary"]


def test_find_label_column() -> None:
    assert find_label_column(["a", " Label "]) in {"Label", " Label "}
    assert find_label_column(["a", "Class"]) == "Class"
    assert find_label_column(["a", "b"]) is None
