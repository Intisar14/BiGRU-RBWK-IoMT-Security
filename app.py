"""Simple FastAPI backend for the BiGRU/RBWK IoMT Intrusion Detection interface."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.models import BiGRURBWKClassifier
from src.preprocessing import IoMTPreprocessor, reshape_for_bigru

BASE_DIR = Path(r"D:\IoMT-BiGRU-RBWK")
ARTIFACTS_DIR = BASE_DIR / "artifacts"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="IoMT BiGRU/RBWK Intrusion Detection")

# Cache loaded models and preprocessors in memory after the first request
_CACHE: Dict[str, Dict[str, Any]] = {}


class PredictRequest(BaseModel):
    dataset_key: str
    features: Dict[str, Any]


def load_model_bundle(dataset_key: str) -> Dict[str, Any]:
    """Load saved preprocessor, BiGRU/RBWK weights, metrics, and test samples."""
    if dataset_key in _CACHE:
        return _CACHE[dataset_key]

    ds_dir = ARTIFACTS_DIR / dataset_key
    if not ds_dir.exists():
        raise HTTPException(status_code=404, detail=f"Model artifacts not found for '{dataset_key}'.")

    preprocessor: IoMTPreprocessor = joblib.load(ds_dir / "preprocessor.joblib")
    checkpoint = torch.load(ds_dir / "bigru_rbwk.pt", map_location="cpu", weights_only=True)

    model = BiGRURBWKClassifier(
        input_dim=int(checkpoint["input_dim"]),
        hidden_units=int(checkpoint["hidden_units"]),
        num_classes=int(checkpoint["num_classes"]),
        num_layers=int(checkpoint["num_layers"]),
        dropout=float(checkpoint["dropout"]),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    with open(ds_dir / "summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(ds_dir / "samples.json", "r", encoding="utf-8") as f:
        samples = json.load(f)

    bundle = {
        "preprocessor": preprocessor,
        "model": model,
        "seq_len": int(checkpoint["seq_len"]),
        "summary": summary,
        "samples": samples,
    }
    _CACHE[dataset_key] = bundle
    return bundle


@app.get("/")
def home() -> FileResponse:
    """Serve the single-page web interface."""
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/overview")
def overview() -> Dict[str, Any]:
    """Return evaluation metrics, confusion matrices, baselines, and feature metadata."""
    datasets = {}
    for key in ("wustl_ehms", "ecu_ioht"):
        bundle = load_model_bundle(key)
        s = bundle["summary"]
        # Pick top 10 key features for the form (all 6 for ECU-IoHT)
        key_features = [f["name"] for f in s["ranked_features"][:10]]
        datasets[key] = {
            "dataset_key": key,
            "class_names": s["class_names"],
            "metrics": s["metrics"],
            "baselines": s["baselines"],
            "test_counts": s["test_counts"],
            "key_features": key_features,
            "feature_stats": s["feature_stats"],
            "feature_defaults": s["feature_defaults"],
        }
    return {"datasets": datasets}


@app.get("/api/samples/{dataset_key}")
def get_samples(dataset_key: str) -> Dict[str, Any]:
    """Return held-out test samples so the user can test real traffic rows."""
    bundle = load_model_bundle(dataset_key)
    return {"samples": bundle["samples"]}


@app.post("/api/predict")
def predict(req: PredictRequest) -> Dict[str, Any]:
    """Preprocess user inputs and return BiGRU/RBWK class prediction & probabilities."""
    bundle = load_model_bundle(req.dataset_key)
    prep: IoMTPreprocessor = bundle["preprocessor"]
    model: BiGRURBWKClassifier = bundle["model"]
    seq_len: int = bundle["seq_len"]
    class_names: List[str] = prep.class_names_

    # Fill any omitted features with the dataset median/mode default
    row: Dict[str, Any] = {}
    for col in prep.feature_names:
        val = req.features.get(col, prep.feature_defaults_.get(col))
        row[col] = np.nan if val in (None, "") else val

    # Run the saved preprocessing pipeline (Label Encode -> Impute -> Z-Score -> RFE-SVM)
    t0 = time.perf_counter()
    transformed = prep.transform_records([row])
    X_seq = reshape_for_bigru(transformed["X_selected"], seq_len)

    with torch.no_grad():
        logits = model(torch.from_numpy(X_seq))
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    pred_idx = int(np.argmax(probs))
    pred_label = class_names[pred_idx]

    return {
        "predicted_class": pred_label,
        "is_attack": pred_label not in ("Normal", "No Attack"),
        "confidence": round(float(probs[pred_idx]), 4),
        "probabilities": {class_names[i]: round(float(probs[i]), 4) for i in range(len(class_names))},
        "latency_ms": round(latency_ms, 2),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
