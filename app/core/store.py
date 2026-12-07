"""File-backed storage for datasets, models and detection history."""

from __future__ import annotations

import json
import threading
import uuid
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from app.config import Settings
from app.core.data import LABEL_COLUMN, json_safe, profile_dataframe


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Store:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_directories()
        self._lock = threading.RLock()
        self._detection_count: int | None = None

    @staticmethod
    def _write_json(path: Path, payload: Any) -> None:
        path.write_text(json.dumps(json_safe(payload), indent=2), encoding="utf-8")

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))

    # Datasets ---------------------------------------------------------

    def dataset_dir(self, dataset_id: str) -> Path:
        return self.settings.datasets_dir / dataset_id

    def create_dataset(
        self,
        *,
        name: str,
        df: pd.DataFrame,
        source: str = "upload",
        cleaning: dict[str, Any] | None = None,
        profile: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        dataset_id = uuid.uuid4().hex[:12]
        directory = self.dataset_dir(dataset_id)
        directory.mkdir(parents=True, exist_ok=False)

        df.to_csv(directory / "data.csv", index=False)
        cleaning = cleaning or {}
        profile = profile or profile_dataframe(df, cleaning)
        class_counts = profile.get("class_counts", {})

        meta = {
            "id": dataset_id,
            "name": name.strip() or f"Dataset {dataset_id}",
            "source": source,
            "created_at": _utc_now(),
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "feature_count": int(profile.get("feature_count", df.shape[1] - 1)),
            "label_column": LABEL_COLUMN,
            "classes": class_counts,
            "attack_types": [label for label in class_counts if label != "BENIGN"],
            "attack_rate": profile.get("attack_rate", 0.0),
            "quality_score": profile.get("quality_score", 0.0),
            "cleaning": cleaning,
        }
        with self._lock:
            self._write_json(directory / "meta.json", meta)
            self._write_json(directory / "profile.json", profile)
        return json_safe(meta)

    def list_datasets(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for directory in self.settings.datasets_dir.iterdir():
            meta_path = directory / "meta.json"
            if directory.is_dir() and meta_path.exists():
                try:
                    items.append(self._read_json(meta_path))
                except (json.JSONDecodeError, OSError):
                    continue
        items.sort(key=lambda item: item.get("created_at", ""), reverse=True)
        return json_safe(items)

    def get_dataset(self, dataset_id: str) -> dict[str, Any]:
        meta_path = self.dataset_dir(dataset_id) / "meta.json"
        if not meta_path.exists():
            raise KeyError(f"Dataset {dataset_id} not found.")
        return json_safe(self._read_json(meta_path))

    def get_profile(self, dataset_id: str) -> dict[str, Any]:
        path = self.dataset_dir(dataset_id) / "profile.json"
        if not path.exists():
            raise KeyError(f"Profile for dataset {dataset_id} not found.")
        return self._read_json(path)

    def load_dataframe(self, dataset_id: str) -> pd.DataFrame:
        path = self.dataset_dir(dataset_id) / "data.csv"
        if not path.exists():
            raise KeyError(f"Dataset {dataset_id} not found.")
        return pd.read_csv(path, low_memory=False)

    def preview(self, dataset_id: str, limit: int = 50, offset: int = 0) -> dict[str, Any]:
        path = self.dataset_dir(dataset_id) / "data.csv"
        if not path.exists():
            raise KeyError(f"Dataset {dataset_id} not found.")
        limit = max(1, min(int(limit), 5000))
        offset = max(0, int(offset))
        frame = pd.read_csv(path, nrows=offset + limit, low_memory=False)
        page = frame.iloc[offset : offset + limit].reset_index(drop=True)
        meta = self.get_dataset(dataset_id)
        return json_safe(
            {
                "rows": meta.get("rows", len(frame)),
                "offset": offset,
                "limit": limit,
                "columns": [str(column) for column in page.columns],
                "records": page.to_dict(orient="records"),
            }
        )

    def delete_dataset(self, dataset_id: str) -> None:
        directory = self.dataset_dir(dataset_id)
        if not directory.exists():
            raise KeyError(f"Dataset {dataset_id} not found.")
        with self._lock:
            for path in sorted(directory.rglob("*"), reverse=True):
                if path.is_file():
                    path.unlink(missing_ok=True)
                elif path.is_dir():
                    path.rmdir()
            directory.rmdir()

    # Models -----------------------------------------------------------

    def model_dir(self, model_id: str) -> Path:
        return self.settings.models_dir / model_id

    def list_models(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        heavy = {"roc_curve", "pr_curve", "classification_report", "feature_importance"}
        for directory in self.settings.models_dir.iterdir():
            meta_path = directory / "meta.json"
            if not (directory.is_dir() and meta_path.exists()):
                continue
            try:
                meta = self._read_json(meta_path)
            except (json.JSONDecodeError, OSError):
                continue
            metrics = meta.get("metrics")
            if isinstance(metrics, dict):
                meta["metrics"] = {k: v for k, v in metrics.items() if k not in heavy}
            items.append(meta)
        items.sort(key=lambda item: item.get("created_at", ""), reverse=True)
        return json_safe(items)

    def get_model(self, model_id: str) -> dict[str, Any]:
        meta_path = self.model_dir(model_id) / "meta.json"
        if not meta_path.exists():
            raise KeyError(f"Model {model_id} not found.")
        return json_safe(self._read_json(meta_path))

    def delete_model(self, model_id: str) -> None:
        directory = self.model_dir(model_id)
        if not directory.exists():
            raise KeyError(f"Model {model_id} not found.")
        with self._lock:
            for path in sorted(directory.rglob("*"), reverse=True):
                if path.is_file():
                    path.unlink(missing_ok=True)
                elif path.is_dir():
                    path.rmdir()
            directory.rmdir()

    def test_sample(
        self,
        model_id: str,
        limit: int = 500,
        label: str | None = None,
        seed: int = 42,
    ) -> list[dict[str, Any]]:
        path = self.model_dir(model_id) / "test_sample.csv"
        if not path.exists():
            raise KeyError(f"Test sample for model {model_id} not found.")
        frame = pd.read_csv(path, low_memory=False)
        if label:
            wanted = label.strip().lower()
            if wanted in {"attack", "attacks", "malicious"}:
                frame = frame[frame[LABEL_COLUMN].astype(str) != "BENIGN"]
            else:
                frame = frame[frame[LABEL_COLUMN].astype(str).str.lower() == wanted]
        if frame.empty:
            return []
        limit = max(1, min(int(limit), len(frame)))
        sampled = frame.sample(n=limit, random_state=seed)
        return json_safe(sampled.reset_index(drop=True).to_dict(orient="records"))

    def model_report(self, model_id: str) -> str:
        path = self.model_dir(model_id) / "report.md"
        if not path.exists():
            raise KeyError(f"Report for model {model_id} not found.")
        return path.read_text(encoding="utf-8")

    # Detections -------------------------------------------------------

    def _count_detections(self) -> int:
        path = self.settings.detections_path
        if not path.exists():
            return 0
        with path.open("r", encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())

    def record_detections(
        self,
        *,
        model_meta: dict[str, Any],
        results: list[dict[str, Any]],
        source: str,
        batch_id: str | None = None,
    ) -> int:
        if not results:
            return 0
        timestamp = _utc_now()
        batch_id = batch_id or uuid.uuid4().hex[:10]
        rows = [
            {
                "id": uuid.uuid4().hex[:10],
                "timestamp": timestamp,
                "batch_id": batch_id,
                "model_id": model_meta.get("id"),
                "model_name": model_meta.get("name"),
                "source": source,
                "predicted": result.get("predicted"),
                "actual": result.get("actual"),
                "is_attack": bool(result.get("is_attack")),
                "confidence": result.get("confidence"),
                "attack_probability": result.get("attack_probability"),
                "risk": result.get("risk"),
            }
            for result in results
        ]

        path = self.settings.detections_path
        with self._lock:
            if self._detection_count is None:
                self._detection_count = self._count_detections()
            with path.open("a", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(json_safe(row), separators=(",", ":")) + "\n")
            self._detection_count += len(rows)

            limit = self.settings.history_limit
            if self._detection_count > limit:
                lines = [
                    line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
                ]
                keep = lines[-limit:]
                path.write_text("\n".join(keep) + "\n", encoding="utf-8")
                self._detection_count = len(keep)
        return len(rows)

    def list_detections(self, limit: int = 200) -> list[dict[str, Any]]:
        path = self.settings.detections_path
        if not path.exists():
            return []
        limit = max(1, min(int(limit), self.settings.history_limit))
        lines = [
            line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        items = []
        for line in lines[-limit:]:
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return items

    def detection_summary(self) -> dict[str, Any]:
        items = self.list_detections(limit=self.settings.history_limit)
        total = len(items)
        attacks = sum(1 for item in items if item.get("is_attack"))
        risks: dict[str, int] = {}
        by_model: dict[str, int] = {}
        by_source: dict[str, int] = {}
        for item in items:
            risk = str(item.get("risk", "Unknown"))
            model = str(item.get("model_name", "Unknown"))
            source = str(item.get("source", "unknown"))
            risks[risk] = risks.get(risk, 0) + 1
            by_model[model] = by_model.get(model, 0) + 1
            by_source[source] = by_source.get(source, 0) + 1
        timeline = [
            {
                "timestamp": item.get("timestamp"),
                "attack_probability": item.get("attack_probability"),
                "is_attack": item.get("is_attack"),
                "risk": item.get("risk"),
            }
            for item in items[-120:]
        ]
        return json_safe(
            {
                "total": total,
                "attacks": attacks,
                "benign": total - attacks,
                "attack_rate": (attacks / total) if total else 0.0,
                "risks": risks,
                "by_model": by_model,
                "by_source": by_source,
                "timeline": timeline,
                "recent": list(reversed(items[-20:])),
            }
        )

    def clear_detections(self) -> None:
        with self._lock:
            self.settings.detections_path.write_text("", encoding="utf-8")
            self._detection_count = 0


@lru_cache
def get_store() -> Store:
    from app.config import get_settings

    return Store(get_settings())
