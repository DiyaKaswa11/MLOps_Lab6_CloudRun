"""Flask API that serves the text topic classifier. Designed for Google Cloud Run."""
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, request

MODEL_DIR = Path(__file__).parent / "model"
MAX_TEXTS = 50
MAX_CHARS = 5000
# Below this confidence the API answers "uncertain" instead of guessing.
# Set per deployment with an environment variable, without rebuilding the image.
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.0"))
# Cloud Run sets K_REVISION to the name of the revision serving the request
REVISION = os.getenv("K_REVISION", "local")

app = Flask(__name__)
model = joblib.load(MODEL_DIR / "model.joblib")
metadata = json.loads((MODEL_DIR / "metadata.json").read_text())


def log(severity, message, **fields):
    """Structured log: one JSON object per line. Cloud Logging reads 'severity' and 'message'."""
    print(json.dumps({"severity": severity, "message": message, "revision": REVISION, **fields}),
          file=sys.stdout, flush=True)


def validate(payload):
    """Accepts {"text": "..."} or {"texts": ["...", ...]} and checks every text."""
    if not isinstance(payload, dict):
        raise ValueError("Send a JSON object with a 'text' or 'texts' field")
    if "text" in payload:
        texts = [payload["text"]]
    elif "texts" in payload:
        texts = payload["texts"]
    else:
        raise ValueError("Send a JSON object with a 'text' or 'texts' field")
    if not isinstance(texts, list) or not 1 <= len(texts) <= MAX_TEXTS:
        raise ValueError(f"'texts' must be a list of 1 to {MAX_TEXTS} strings")
    for text in texts:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Each text must be a non-empty string")
        if len(text) > MAX_CHARS:
            raise ValueError(f"Each text must be at most {MAX_CHARS} characters")
    return texts


@app.get("/")
def index():
    return jsonify(
        service="Text topic classifier",
        topics=metadata["topics"],
        revision=REVISION,
        endpoints={"GET /health": "status", "GET /model-info": "model details",
                   "POST /predict": 'JSON {"text": "..."} or {"texts": ["...", "..."]}'},
    )


@app.get("/health")
def health():
    return jsonify(status="healthy", revision=REVISION, model_version=metadata["model_version"])


@app.get("/model-info")
def model_info():
    return jsonify({**metadata, "confidence_threshold": CONFIDENCE_THRESHOLD, "revision": REVISION})


@app.post("/predict")
def predict():
    start = time.perf_counter()
    try:
        texts = validate(request.get_json(silent=True))
    except ValueError as error:
        log("WARNING", "Rejected request", error=str(error))
        return jsonify(error=str(error)), 400

    probabilities = model.predict_proba(texts)
    classes = [str(c) for c in model.classes_]
    results = []
    for probs in probabilities:
        best = int(np.argmax(probs))
        confidence = float(probs[best])
        results.append({
            "topic": classes[best] if confidence >= CONFIDENCE_THRESHOLD else "uncertain",
            "best_guess": classes[best],
            "confidence": round(confidence, 4),
            "probabilities": {c: round(float(p), 4) for c, p in zip(classes, probs)},
        })

    latency_ms = round((time.perf_counter() - start) * 1000, 1)
    log("INFO", "Prediction served", count=len(texts),
        topics=[r["topic"] for r in results], latency_ms=latency_ms)
    return jsonify(revision=REVISION, model_version=metadata["model_version"],
                   confidence_threshold=CONFIDENCE_THRESHOLD, predictions=results)
