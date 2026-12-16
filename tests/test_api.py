
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "ok"
    assert data["service_version"] == "1.2"
    assert data["api_version"] == "v1"
    assert data["model_version"] == "1.0"


def test_model_info(client):
    response = client.get("/model-info")

    assert response.status_code == 200

    data = response.json()
    assert data["architecture"] == "convnext_tiny"
    assert data["num_classes"] == 23
    assert data["threshold"] == 0.4
    assert data["model_version"] == "1.0"


def test_predict_success(client):
    image_path = ROOT / "artifacts/etalon_images/950500.jpg"

    with open(image_path, "rb") as image_file:
        response = client.post(
            "/predict",
            files={"file": ("poster.jpg", image_file, "image/jpeg")}
        )

    assert response.status_code == 200

    data = response.json()

    assert data["service_version"] == "1.2"
    assert data["api_version"] == "v1"
    assert data["model_version"] == "1.0"
    assert data["model"] == "convnext_tiny"
    assert data["threshold"] == 0.4

    predicted_genres = {
        item["genre"] for item in data["predictions"]
    }

    assert predicted_genres == {
        "Drama",
        "Fantasy",
        "Mystery",
        "Romance",
        "Thriller"
    }

    for item in data["predictions"]:
        assert 0.4 <= item["probability"] <= 1.0


def test_predict_invalid_image(client):
    response = client.post(
        "/predict",
        files={"file": ("bad.jpg", b"not an image", "image/jpeg")}
    )

    assert response.status_code == 422


def test_predict_missing_file(client):
    response = client.post("/predict")

    assert response.status_code == 422
