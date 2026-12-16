
import io
import json
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms
from torchvision.models import convnext_tiny

from fastapi import FastAPI, File, UploadFile, HTTPException


BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS = BASE_DIR / "artifacts"

SERVICE_VERSION = "1.2"
API_VERSION = "v1"

app = FastAPI(
    title="Movie Genre Classification API",
    version=SERVICE_VERSION
)


@lru_cache(maxsize=1)
def load_model():
    checkpoint = torch.load(
        ARTIFACTS / "best_model.pt",
        map_location="cpu",
        weights_only=True
    )

    model = convnext_tiny(weights=None)
    model.classifier[-1] = nn.Linear(
        model.classifier[-1].in_features,
        checkpoint["num_classes"]
    )

    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    return model, checkpoint


def preprocess(image, config):
    image = ImageOps.pad(
        image.convert("RGB"),
        (config["size"], config["size"]),
        method=Image.Resampling.BICUBIC,
        color=tuple(config["padding_color"])
    )

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=config["normalize_mean"],
            std=config["normalize_std"]
        )
    ])

    return transform(image).unsqueeze(0)


@app.get("/health")
def health():
    with open(ARTIFACTS / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)

    return {
        "status": "ok",
        "service_version": SERVICE_VERSION,
        "api_version": API_VERSION,
        "model_version": meta["model_version"]
    }


@app.get("/model-info")
def model_info():
    with open(ARTIFACTS / "meta.json", encoding="utf-8") as f:
        return json.load(f)


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    content = await file.read()

    try:
        image = Image.open(io.BytesIO(content))
        image.load()
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=422,
            detail="Invalid image file"
        )

    model, checkpoint = load_model()

    tensor = preprocess(image, checkpoint["preprocessing"])

    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.sigmoid(logits)[0].tolist()

    genres = checkpoint["target_genres"]
    threshold = checkpoint["threshold"]

    predictions = [
        {
            "genre": genre,
            "probability": round(prob, 4)
        }
        for genre, prob in zip(genres, probabilities)
        if prob >= threshold
    ]

    predictions.sort(
        key=lambda item: item["probability"],
        reverse=True
    )

    with open(ARTIFACTS / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)

    return {
        "service_version": SERVICE_VERSION,
        "api_version": API_VERSION,
        "model_version": meta["model_version"],
        "model": checkpoint["architecture"],
        "threshold": threshold,
        "predictions": predictions
    }
