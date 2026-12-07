"""Environment-driven configuration for DDoS Sentinel."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _default_data_dir() -> Path:
    """Vercel functions can only write to /tmp."""
    if os.getenv("VERCEL"):
        return Path("/tmp/ddos-data")
    return Path("data")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DDOS_",
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "DDoS Sentinel"
    app_version: str = "1.0.0"
    api_prefix: str = "/api"

    data_dir: Path = Field(default_factory=_default_data_dir)

    max_upload_mb: int = 60
    max_dataset_rows: int = 120_000
    max_train_rows: int = 40_000
    max_prediction_records: int = 10_000
    history_limit: int = 10_000

    default_test_size: float = 0.2
    default_n_estimators: int = 100
    default_max_depth: int | None = 18
    default_sample_limit: int = 12_000
    random_state: int = 42

    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"

    @property
    def resolved_data_dir(self) -> Path:
        path = self.data_dir
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path.resolve()

    @property
    def datasets_dir(self) -> Path:
        return self.resolved_data_dir / "datasets"

    @property
    def models_dir(self) -> Path:
        return self.resolved_data_dir / "models"

    @property
    def samples_dir(self) -> Path:
        return self.resolved_data_dir / "samples"

    @property
    def detections_path(self) -> Path:
        return self.resolved_data_dir / "detections.jsonl"

    @property
    def bundled_sample_path(self) -> Path:
        return self.samples_dir / "cicids_morning_sample.csv"

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    def ensure_directories(self) -> None:
        for directory in (
            self.resolved_data_dir,
            self.datasets_dir,
            self.models_dir,
            self.samples_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
