"""REST endpoints for DDoS Sentinel."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.config import get_settings
from app.core.data import (
    KEY_FEATURES,
    SUPPORTED_SUFFIXES,
    clean_dataframe,
    profile_dataframe,
    read_table,
)
from app.core.modeling import (
    TrainConfig,
    evaluate_predictions,
    load_artifact,
    model_feature_payload,
    predict_records,
    train_and_save,
)
from app.core.store import Store, get_store
from app.core.synthetic import generate_demo_dataset
from app.schemas import (
    DemoTrainRequest,
    DetectRequest,
    SampleDatasetRequest,
    SyntheticDatasetRequest,
    TrainRequest,
)

router = APIRouter()


def store() -> Store:
    return get_store()


def _clean_and_profile(
    df: pd.DataFrame,
    *,
    max_rows: int,
    name: str,
    source: str,
) -> tuple[dict, dict]:
    settings = get_settings()
    cleaned, cleaning = clean_dataframe(
        df, max_rows=max_rows, random_state=settings.random_state
    )
    profile = profile_dataframe(cleaned, cleaning)
    meta = store().create_dataset(
        name=name,
        df=cleaned,
        source=source,
        cleaning=cleaning,
        profile=profile,
    )
    return meta, cleaning


@router.get("/health")
def health() -> dict:
    settings = get_settings()
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "sample_available": settings.bundled_sample_path.exists(),
    }


@router.get("/overview")
def overview() -> dict:
    settings = get_settings()
    datasets = store().list_datasets()
    models = store().list_models()
    summary = store().detection_summary()
    sample = None
    path = settings.bundled_sample_path
    if path.exists():
        sample = {
            "name": path.name,
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "rows": 4000,
            "description": "CICIDS2017 Friday morning capture slice (BENIGN + Bot)",
        }
    return {
        "app": settings.app_name,
        "version": settings.app_version,
        "datasets": len(datasets),
        "models": len(models),
        "detections": summary["total"],
        "attacks": summary["attacks"],
        "attack_rate": summary["attack_rate"],
        "recent_datasets": datasets[:5],
        "recent_models": models[:5],
        "sample": sample,
        "key_features": KEY_FEATURES,
    }


@router.get("/samples")
def list_samples() -> dict:
    settings = get_settings()
    path = settings.bundled_sample_path
    if not path.exists():
        return {"samples": []}
    return {
        "samples": [
            {
                "key": "cicids_morning",
                "name": "CICIDS2017 morning (BENIGN + Bot)",
                "file": path.name,
                "rows": 4000,
                "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                "description": (
                    "Compact slice of the Friday morning capture used by the original "
                    "notebook. Contains BENIGN and Bot traffic."
                ),
            }
        ]
    }


@router.post("/datasets/upload", status_code=201)
async def upload_dataset(
    file: UploadFile = File(...),
    name: str | None = Form(None),
    max_rows: int | None = Form(None),
) -> dict:
    settings = get_settings()
    filename = file.filename or "upload.csv"
    suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type {suffix or '(none)'}. "
                f"Use one of: {', '.join(sorted(SUPPORTED_SUFFIXES))}."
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
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read the file: {exc}") from exc

    limit = min(max_rows or settings.max_dataset_rows, settings.max_dataset_rows)
    try:
        meta, cleaning = _clean_and_profile(
            df,
            max_rows=limit,
            name=(name or filename.rsplit(".", 1)[0]).strip() or "Uploaded dataset",
            source="upload",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"dataset": meta, "cleaning": cleaning}


@router.post("/datasets/sample", status_code=201)
def create_sample_dataset(payload: SampleDatasetRequest) -> dict:
    settings = get_settings()
    path = settings.bundled_sample_path
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="The bundled CICIDS sample is missing from data/samples/.",
        )
    try:
        df = read_table(path)
        meta, cleaning = _clean_and_profile(
            df, max_rows=payload.max_rows, name=payload.name, source="bundled"
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"dataset": meta, "cleaning": cleaning}


@router.post("/datasets/synthetic", status_code=201)
def create_synthetic_dataset(payload: SyntheticDatasetRequest) -> dict:
    df = generate_demo_dataset(
        rows=payload.rows,
        attack_fraction=payload.attack_fraction,
        seed=payload.seed,
    )
    try:
        meta, cleaning = _clean_and_profile(
            df, max_rows=payload.rows, name=payload.name, source="synthetic"
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"dataset": meta, "cleaning": cleaning}


@router.get("/datasets")
def list_datasets() -> dict:
    return {"datasets": store().list_datasets()}


@router.get("/datasets/{dataset_id}")
def get_dataset(dataset_id: str) -> dict:
    try:
        return store().get_dataset(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/datasets/{dataset_id}/profile")
def get_profile(dataset_id: str) -> dict:
    try:
        return store().get_profile(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/datasets/{dataset_id}/preview")
def preview_dataset(dataset_id: str, limit: int = 50, offset: int = 0) -> dict:
    try:
        return store().preview(dataset_id, limit=limit, offset=offset)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/datasets/{dataset_id}")
def delete_dataset(dataset_id: str) -> dict:
    try:
        store().delete_dataset(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"deleted": dataset_id}


@router.post("/models/train", status_code=201)
def train_model(payload: TrainRequest) -> dict:
    settings = get_settings()
    try:
        dataset_meta = store().get_dataset(payload.dataset_id)
        df = store().load_dataframe(payload.dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    sample_limit = payload.sample_limit
    if sample_limit is None or sample_limit > settings.max_train_rows:
        sample_limit = min(settings.max_train_rows, sample_limit or settings.max_train_rows)

    config = TrainConfig(
        test_size=payload.test_size,
        n_estimators=payload.n_estimators,
        max_depth=payload.max_depth,
        min_samples_split=payload.min_samples_split,
        min_samples_leaf=payload.min_samples_leaf,
        class_weight=None if payload.class_weight == "none" else payload.class_weight,
        sample_limit=sample_limit,
        stratify=payload.stratify,
        random_state=settings.random_state,
    )
    try:
        meta = train_and_save(
            df,
            config,
            settings.models_dir,
            dataset_meta,
            name=payload.name or None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"model": meta}


@router.post("/models/demo", status_code=201)
def train_demo(payload: DemoTrainRequest) -> dict:
    settings = get_settings()
    df = generate_demo_dataset(
        rows=payload.rows,
        attack_fraction=payload.attack_fraction,
        seed=settings.random_state,
    )
    meta_ds, _ = _clean_and_profile(
        df, max_rows=payload.rows, name="Synthetic DDoS demo dataset", source="synthetic"
    )
    config = TrainConfig(
        n_estimators=payload.n_estimators,
        sample_limit=payload.sample_limit,
        random_state=settings.random_state,
    )
    try:
        model_meta = train_and_save(
            store().load_dataframe(meta_ds["id"]),
            config,
            settings.models_dir,
            meta_ds,
            name=payload.name or "Synthetic DDoS demo · Random Forest",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"dataset": meta_ds, "model": model_meta}


@router.get("/models")
def list_models() -> dict:
    return {"models": store().list_models()}


@router.get("/models/{model_id}")
def get_model(model_id: str) -> dict:
    try:
        return store().get_model(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/models/{model_id}/features")
def get_model_features(model_id: str) -> dict:
    settings = get_settings()
    try:
        artifact = load_artifact(settings.models_dir, model_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return model_feature_payload(artifact, KEY_FEATURES)


@router.get("/models/{model_id}/sample")
def get_model_sample(model_id: str, limit: int = 50, label: str | None = None) -> dict:
    try:
        records = store().test_sample(model_id, limit=limit, label=label)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"records": records, "count": len(records)}


@router.get("/models/{model_id}/report")
def get_model_report(model_id: str) -> dict:
    try:
        return {"report": store().model_report(model_id)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/models/{model_id}")
def delete_model(model_id: str) -> dict:
    try:
        store().delete_model(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"deleted": model_id}


@router.post("/detect")
def detect(payload: DetectRequest) -> dict:
    settings = get_settings()
    try:
        artifact = load_artifact(settings.models_dir, payload.model_id)
        model_meta = store().get_model(payload.model_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    records: list[dict] | pd.DataFrame
    if payload.records:
        if len(payload.records) > settings.max_prediction_records:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Too many records ({len(payload.records)}). Limit is "
                    f"{settings.max_prediction_records}."
                ),
            )
        records = payload.records[: payload.limit]
        source = "manual"
    elif payload.dataset_id:
        try:
            df = store().load_dataframe(payload.dataset_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if len(df) > payload.limit:
            df = df.sample(n=payload.limit, random_state=settings.random_state)
        records = df
        source = "dataset"
    else:
        try:
            sample = store().test_sample(
                payload.model_id, limit=payload.limit, label=payload.label_filter
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not sample:
            raise HTTPException(
                status_code=400,
                detail="The model has no held-out test sample to score.",
            )
        records = pd.DataFrame(sample)
        source = "test_sample"

    if isinstance(records, pd.DataFrame) and records.empty:
        raise HTTPException(status_code=400, detail="No records to score.")

    try:
        results = predict_records(
            artifact,
            records,
            explain=payload.explain,
            top_k=payload.top_k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    evaluation = evaluate_predictions(results)
    attacks = sum(1 for row in results if row.get("is_attack"))
    confidence = (
        sum(float(row.get("attack_probability") or 0) for row in results) / len(results)
        if results
        else 0.0
    )
    saved = 0
    if payload.save and results:
        saved = store().record_detections(
            model_meta=model_meta, results=results, source=source
        )

    return {
        "model_id": payload.model_id,
        "model_name": model_meta.get("name"),
        "source": source,
        "count": len(results),
        "attack_count": attacks,
        "benign_count": len(results) - attacks,
        "attack_rate": attacks / len(results) if results else 0.0,
        "average_attack_probability": round(confidence, 6),
        "results": results,
        "evaluation": evaluation,
        "saved": saved,
    }


@router.get("/detections")
def list_detections(limit: int = 200) -> dict:
    return {"detections": store().list_detections(limit=limit)}


@router.get("/detections/summary")
def detection_summary() -> dict:
    return store().detection_summary()


@router.delete("/detections")
def clear_detections() -> dict:
    store().clear_detections()
    return {"cleared": True}
