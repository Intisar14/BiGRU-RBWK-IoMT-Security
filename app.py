"""FastAPI single-page inference & evaluation server for the IoMT BiGRU/RBWK models."""

from __future__ import annotations

import csv
import io
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.models import BiGRURBWKClassifier
from src.preprocessing import IoMTPreprocessor, reshape_for_bigru


BASE_DIR = Path(r"D:\IoMT-BiGRU-RBWK")
ARTIFACTS_DIR = BASE_DIR / "artifacts"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="IoMT BiGRU/RBWK Intrusion Detection Interface", version="1.0.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class PredictRequest(BaseModel):
    dataset_key: str
    features: Dict[str, Any]
    threshold: float = 0.5


class BatchPredictRequest(BaseModel):
    dataset_key: str
    rows: Optional[List[Dict[str, Any]]] = None
    csv_text: Optional[str] = None
    threshold: float = 0.5


_REGISTRY: Dict[str, Dict[str, Any]] = {}


def _load_bundle(dataset_key: str) -> Dict[str, Any]:
    if dataset_key in _REGISTRY:
        return _REGISTRY[dataset_key]

    ds_dir = ARTIFACTS_DIR / dataset_key
    if not ds_dir.exists():
        raise HTTPException(status_code=404, detail=f"Artifacts for '{dataset_key}' not found. Run training first.")

    prep: IoMTPreprocessor = joblib.load(ds_dir / "preprocessor.joblib")
    ckpt = torch.load(ds_dir / "bigru_rbwk.pt", map_location="cpu", weights_only=True)
    model = BiGRURBWKClassifier(
        input_dim=int(ckpt["input_dim"]),
        hidden_units=int(ckpt["hidden_units"]),
        num_classes=int(ckpt["num_classes"]),
        num_layers=int(ckpt["num_layers"]),
        dropout=float(ckpt["dropout"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    with open(ds_dir / "summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(ds_dir / "samples.json", "r", encoding="utf-8") as f:
        samples = json.load(f)

    bundle = {
        "preprocessor": prep,
        "model": model,
        "seq_len": int(ckpt["seq_len"]),
        "summary": summary,
        "samples": samples,
    }
    _REGISTRY[dataset_key] = bundle
    return bundle


@app.get("/")
def serve_spa() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/overview")
def get_overview() -> Dict[str, Any]:
    datasets: Dict[str, Any] = {}
    for key in ("wustl_ehms", "ecu_ioht"):
        ds_dir = ARTIFACTS_DIR / key
        if (ds_dir / "summary.json").exists():
            bundle = _load_bundle(key)
            datasets[key] = bundle["summary"]
    return {"datasets": datasets}


@app.get("/api/samples/{dataset_key}")
def get_samples(dataset_key: str, class_name: Optional[str] = None) -> Dict[str, Any]:
    bundle = _load_bundle(dataset_key)
    samples = bundle["samples"]
    if class_name:
        samples = [s for s in samples if s["true_class"] == class_name]
    return {"dataset_key": dataset_key, "count": len(samples), "samples": samples}


@app.post("/api/predict")
def predict_single(req: PredictRequest) -> Dict[str, Any]:
    bundle = _load_bundle(req.dataset_key)
    prep: IoMTPreprocessor = bundle["preprocessor"]
    model: BiGRURBWKClassifier = bundle["model"]
    seq_len: int = bundle["seq_len"]
    class_names: List[str] = prep.class_names_

    # Fill missing fields with fitted defaults if user omitted optional inputs
    row: Dict[str, Any] = {}
    for col in prep.feature_names:
        val = req.features.get(col, prep.feature_defaults_.get(col))
        if val == "" or val is None:
            row[col] = np.nan
        else:
            row[col] = val

    t0 = time.perf_counter()
    transformed = prep.transform_records([row])
    X_sel = transformed["X_selected"]
    X_z_all = transformed["X_z_all"]
    outlier_flags = transformed["outlier_flags"][0]
    X_seq = reshape_for_bigru(X_sel, seq_len)

    with torch.no_grad():
        logits = model(torch.from_numpy(X_seq))
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    if len(class_names) == 2:
        pred_idx = 1 if float(probs[1]) >= req.threshold else 0
    else:
        pred_idx = int(np.argmax(probs))

    prob_map = {class_names[i]: round(float(probs[i]), 6) for i in range(len(class_names))}

    # Top RFE-SVM selected features breakdown for interpretability
    ranked_selected = sorted(
        prep.selected_features_,
        key=lambda fn: prep.feature_importance_.get(fn, 0.0),
        reverse=True,
    )[:12]
    top_features_detail = []
    for fn in ranked_selected:
        idx = prep.feature_names.index(fn)
        raw_val = req.features.get(fn, prep.feature_defaults_.get(fn))
        top_features_detail.append(
            {
                "name": fn,
                "raw_value": raw_val,
                "z_score": round(float(X_z_all[0, idx]), 4),
                "importance": round(float(prep.feature_importance_.get(fn, 0.0)), 4),
                "outlier_capped": fn in outlier_flags,
            }
        )

    return {
        "dataset_key": req.dataset_key,
        "predicted_class": class_names[pred_idx],
        "predicted_idx": pred_idx,
        "is_attack": class_names[pred_idx] not in ("Normal", "No Attack"),
        "confidence": round(float(probs[pred_idx]), 6),
        "probabilities": prob_map,
        "latency_ms": round(latency_ms, 3),
        "sequence_shape": list(X_seq.shape[1:]),
        "outlier_capped_features": outlier_flags,
        "top_features_detail": top_features_detail,
    }


@app.post("/api/predict_batch")
def predict_batch(req: BatchPredictRequest) -> Dict[str, Any]:
    bundle = _load_bundle(req.dataset_key)
    prep: IoMTPreprocessor = bundle["preprocessor"]
    model: BiGRURBWKClassifier = bundle["model"]
    seq_len: int = bundle["seq_len"]
    class_names: List[str] = prep.class_names_

    records: List[Dict[str, Any]] = []
    if req.rows:
        records = req.rows
    elif req.csv_text:
        reader = csv.DictReader(io.StringIO(req.csv_text.strip()))
        records = [dict(r) for r in reader]
    else:
        raise HTTPException(status_code=400, detail="Provide either 'rows' or 'csv_text'.")

    if not records:
        raise HTTPException(status_code=400, detail="No input rows parsed.")

    t0 = time.perf_counter()
    transformed = prep.transform_records(records)
    X_seq = reshape_for_bigru(transformed["X_selected"], seq_len)

    with torch.no_grad():
        logits = model(torch.from_numpy(X_seq))
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
    total_ms = (time.perf_counter() - t0) * 1000.0

    results = []
    class_counts = {c: 0 for c in class_names}
    for i in range(len(records)):
        p = probs[i]
        if len(class_names) == 2:
            pred_idx = 1 if float(p[1]) >= req.threshold else 0
        else:
            pred_idx = int(np.argmax(p))
        cls_name = class_names[pred_idx]
        class_counts[cls_name] += 1
        results.append(
            {
                "row": i + 1,
                "predicted_class": cls_name,
                "is_attack": cls_name not in ("Normal", "No Attack"),
                "confidence": round(float(p[pred_idx]), 4),
                "probabilities": {class_names[j]: round(float(p[j]), 4) for j in range(len(class_names))},
                "outlier_capped_count": len(transformed["outlier_flags"][i]),
            }
        )

    return {
        "dataset_key": req.dataset_key,
        "total_rows": len(records),
        "total_latency_ms": round(total_ms, 3),
        "avg_latency_ms": round(total_ms / len(records), 3),
        "class_distribution": class_counts,
        "predictions": results,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
