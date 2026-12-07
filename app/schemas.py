"""Pydantic request/response models for the DDoS Sentinel API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class APIModel(BaseModel):
    model_config = ConfigDict(protected_namespaces=(), extra="forbid")


class TrainRequest(APIModel):
    dataset_id: str
    name: str | None = None
    test_size: float = Field(0.2, gt=0.05, lt=0.5)
    n_estimators: int = Field(100, ge=10, le=500)
    max_depth: int | None = Field(18, ge=2, le=60)
    min_samples_split: int = Field(2, ge=2, le=50)
    min_samples_leaf: int = Field(1, ge=1, le=50)
    class_weight: Literal["balanced", "balanced_subsample", "none"] = "none"
    sample_limit: int | None = Field(12000, ge=100, le=60000)
    stratify: bool = True


class DemoTrainRequest(APIModel):
    name: str | None = None
    rows: int = Field(8000, ge=500, le=60000)
    attack_fraction: float = Field(0.2, ge=0.02, le=0.6)
    sample_limit: int = Field(8000, ge=100, le=60000)
    n_estimators: int = Field(100, ge=10, le=500)


class SampleDatasetRequest(APIModel):
    name: str = "Bundled CICIDS morning sample"
    max_rows: int = Field(12000, ge=100, le=120000)


class SyntheticDatasetRequest(APIModel):
    name: str = "Synthetic DDoS demo"
    rows: int = Field(8000, ge=300, le=60000)
    attack_fraction: float = Field(0.2, ge=0.02, le=0.6)
    seed: int = 42


class QuickstartRequest(APIModel):
    rows: int = Field(8000, ge=600, le=20000)
    attack_fraction: float = Field(0.2, ge=0.05, le=0.5)
    n_estimators: int = Field(100, ge=20, le=150)


class DetectRequest(APIModel):
    model_id: str
    dataset_id: str | None = None
    records: list[dict[str, Any]] | None = None
    label_filter: str | None = None
    limit: int = Field(100, ge=1, le=1000)
    explain: bool = True
    top_k: int = Field(3, ge=1, le=10)
    save: bool = True
