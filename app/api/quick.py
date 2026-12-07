"""Stateless endpoints used by the Vercel dashboard.

Vercel Functions have an ephemeral filesystem, so these endpoints generate or
clean data, train a Random Forest, score the held-out rows and return everything
in a single response. Nothing needs to survive between requests.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.config import get_settings
from app.core.data import clean_dataframe, profile_dataframe, read_table
from app.core.modeling import (
    TrainConfig,
    evaluate_predictions,
    load_artifact,
    predict_records,
    train_and_save,
)
from app.core.synthetic import generate_demo_dataset
from app.schemas import QuickstartRequest

router = APIRouter()


def _compact_profile(profile: dict[str, Any]) -> dict[str, Any]:
    return {
        "rows": profile["rows"],
        "feature_count": profile["feature_count"],
        "class_counts": profile["class_counts"],
        "attack_rate": profile["attack_rate"],
        "quality_score": profile["quality_score"],
        "quality_notes": profile["quality_notes"],
        "cleaning": profile["cleaning"],
    }


def _train_and_score(
    df: pd.DataFrame,
    *,
    name: str,
    n_estimators: int,
    max_rows: int,
) -> dict[str, Any]:
    settings = get_settings()
    limit = min(int(max_rows), settings.max_train_rows)
    cleaned, cleaning = clean_dataframe(
        df, max_rows=limit, random_state=settings.random_state
    )
    profile = profile_dataframe(cleaned, cleaning)

    workdir = Path(tempfile.mkdtemp(prefix="ddos_quick_"))
    try:
        meta = train_and_save(
            cleaned,
            TrainConfig(
                n_estimators=max(20, min(int(n_estimators), 150)),
                max_depth=settings.default_max_depth,
                sample_limit=min(limit, 30000),
                random_state=settings.random_state,
            ),
            workdir,
            {"id": "quickstart", "name": name},
            name=name,
        )
        artifact = load_artifact(workdir, meta["id"])
        test_frame = pd.read_csv(
            workdir / meta["id"] / "test_sample.csv", low_memory=False
        )
        results = predict_records(artifact, test_frame, explain=True, top_k=3)
        evaluation = evaluate_predictions(results)

        ranked = sorted(
            results,
            key=lambda row: float(row.get("attack_probability") or 0.0),
            reverse=True,
        )
        metrics = meta["metrics"]
        return {
            "profile": _compact_profile(profile),
            "model": {
                "id": meta["id"],
                "name": meta["name"],
                "rows_used": meta["rows_used"],
                "feature_count": meta["feature_count"],
                "training_seconds": meta["training_seconds"],
                "summary": meta["summary"],
                "classes": meta["classes"],
            },
            "metrics": metrics,
            "evaluation": evaluation,
            "feature_importance": metrics.get("feature_importance", [])[:12],
            "results": ranked[:40],
            "probability_series": [
                round(float(row.get("attack_probability") or 0.0), 6)
                for row in results[:1000]
            ],
            "scored_rows": len(results),
        }
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


@router.post("/quickstart")
def quickstart(payload: QuickstartRequest) -> dict[str, Any]:
    """Generate synthetic flows, train a model and score its test split."""
    settings = get_settings()
    df = generate_demo_dataset(
        rows=payload.rows,
        attack_fraction=payload.attack_fraction,
        seed=settings.random_state,
    )
    return _train_and_score(
        df,
        name="Synthetic DDoS demo",
        n_estimators=payload.n_estimators,
        max_rows=payload.rows,
    )


@router.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    max_rows: int = Form(20000),
    n_estimators: int = Form(80),
) -> dict[str, Any]:
    """Clean an uploaded labelled CSV, train a model and score its test split."""
    settings = get_settings()
    filename = file.filename or "upload.csv"
    suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix not in {".csv", ".tsv", ".txt", ".xlsx", ".xls", ".json", ".parquet"}:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type {suffix or '(none)'}. Upload a CSV, TSV, "
                "Excel, JSON or Parquet file with a Label column."
            ),
        )

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(raw) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {settings.max_upload_mb} MB upload limit.",
        )

    try:
        df = read_table(raw, filename=filename)
    except Exception as exc:  # pragma: no cover - depends on the upload
        raise HTTPException(status_code=400, detail=f"Could not read the file: {exc}") from exc

    try:
        return _train_and_score(
            df,
            name=filename.rsplit(".", 1)[0] or "Uploaded traffic",
            n_estimators=n_estimators,
            max_rows=max_rows,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
