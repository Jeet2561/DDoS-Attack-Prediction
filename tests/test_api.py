from __future__ import annotations

import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.synthetic import generate_demo_dataset
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def dataset(client: TestClient) -> dict:
    response = client.post(
        "/api/datasets/synthetic",
        json={"rows": 600, "attack_fraction": 0.2, "name": "pytest synthetic"},
    )
    assert response.status_code == 201, response.text
    return response.json()["dataset"]


@pytest.fixture(scope="module")
def model(client: TestClient, dataset: dict) -> dict:
    response = client.post(
        "/api/models/train",
        json={
            "dataset_id": dataset["id"],
            "name": "pytest RF",
            "n_estimators": 24,
            "sample_limit": 600,
        },
    )
    assert response.status_code == 201, response.text
    return response.json()["model"]


def test_health_and_overview(client: TestClient) -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    overview = client.get("/api/overview")
    assert overview.status_code == 200
    assert overview.json()["app"] == "DDoS Sentinel"


def test_dataset_profile(client: TestClient, dataset: dict) -> None:
    profile = client.get(f"/api/datasets/{dataset['id']}/profile")
    assert profile.status_code == 200
    payload = profile.json()
    assert payload["rows"] > 100
    assert payload["feature_count"] > 10
    assert set(payload["class_counts"]) == {"BENIGN", "DDoS"}
    preview = client.get(f"/api/datasets/{dataset['id']}/preview?limit=10")
    assert preview.status_code == 200
    assert len(preview.json()["records"]) == 10


def test_model_artifacts(client: TestClient, model: dict) -> None:
    features = client.get(f"/api/models/{model['id']}/features")
    assert features.status_code == 200
    assert len(features.json()["feature_names"]) > 10
    assert features.json()["medians"]

    sample = client.get(f"/api/models/{model['id']}/sample?limit=15")
    assert sample.status_code == 200
    assert sample.json()["count"] == 15

    report = client.get(f"/api/models/{model['id']}/report")
    assert report.status_code == 200
    assert report.json()["report"].startswith("# Model report")


def test_detect_test_sample(client: TestClient, model: dict) -> None:
    response = client.post(
        "/api/detect",
        json={"model_id": model["id"], "limit": 40, "explain": True, "top_k": 3},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["count"] == 40
    assert payload["attack_count"] + payload["benign_count"] == 40
    assert payload["evaluation"] is not None
    assert len(payload["results"][0]["explanation"]) <= 3

    history = client.get("/api/detections/summary")
    assert history.status_code == 200
    assert history.json()["total"] >= 40


def test_detect_dataset(client: TestClient, model: dict, dataset: dict) -> None:
    response = client.post(
        "/api/detect",
        json={"model_id": model["id"], "dataset_id": dataset["id"], "limit": 25},
    )
    assert response.status_code == 200, response.text
    assert response.json()["source"] == "dataset"
    assert response.json()["count"] == 25


def test_upload_and_clean(client: TestClient) -> None:
    frame = generate_demo_dataset(rows=200, attack_fraction=0.25, seed=7)
    buffer = io.BytesIO()
    frame.to_csv(buffer, index=False)
    response = client.post(
        "/api/datasets/upload",
        files={"file": ("demo.csv", buffer.getvalue(), "text/csv")},
        data={"name": "pytest upload", "max_rows": "150"},
    )
    assert response.status_code == 201, response.text
    payload = response.json()["dataset"]
    assert payload["rows"] <= 150
    assert payload["source"] == "upload"


def test_clear_history(client: TestClient) -> None:
    response = client.delete("/api/detections")
    assert response.status_code == 200
    assert client.get("/api/detections/summary").json()["total"] == 0


def test_missing_resources(client: TestClient) -> None:
    assert client.get("/api/datasets/nope").status_code == 404
    assert client.get("/api/models/nope").status_code == 404
    assert (
        client.post("/api/models/train", json={"dataset_id": "nope"}).status_code == 404
    )
