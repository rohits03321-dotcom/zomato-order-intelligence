from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
import json
import threading
import time

import joblib
import pandas as pd
import sklearn
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal

from src.partD_retrieval import (
    load_policies,
    load_vector_collection,
    load_embedding_model,
    build_bm25_index,
)
from app.rag import answer as rag_answer
from guardrails.input_guard import check_input
from guardrails.content_policy import check_content
from guardrails.output_guard import sanitize_output


ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
LOG_PATH = ROOT / "logs" / "predictions.jsonl"

RAG_THRESHOLD = 0.25

eta_pipeline = None
cancel_pipeline = None
cancel_threshold = None

policies = None
collection = None
embedding_model = None
bm25_index = None

log_lock = threading.Lock()


class PredictionRequest(BaseModel):
    restaurant_id: int
    order_ts: str
    city: str
    items: int = Field(ge=1)
    order_value_inr: float
    distance_km: float | None = None
    prep_time_min: float | None = None
    rider_load: float | None = None
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: str
    promo_used: int = Field(ge=0, le=1)


class SupportRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def get_model_version(pipeline, filename):
    model_name = type(pipeline.named_steps["model"]).__name__
    return f"{filename}:{model_name}"


def write_prediction_log(endpoint, prediction, confidence, latency_ms, model_version):
    """Write privacy-safe structured JSONL logs. Never log request bodies."""

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "endpoint": endpoint,
        "prediction": prediction,
        "confidence": confidence,
        "latency_ms": round(float(latency_ms), 3),
    }

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    with log_lock:
        with LOG_PATH.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global eta_pipeline, cancel_pipeline, cancel_threshold
    global policies, collection, embedding_model, bm25_index

    eta_pipeline = joblib.load(MODELS_DIR / "eta_pipeline.joblib")
    cancel_pipeline = joblib.load(MODELS_DIR / "cancel_pipeline.joblib")

    with (MODELS_DIR / "cancel_threshold.json").open(
        "r", encoding="utf-8"
    ) as file:
        threshold_data = json.load(file)

    cancel_threshold = float(threshold_data["threshold"])

    policies = load_policies()
    collection = load_vector_collection()
    embedding_model = load_embedding_model()
    bm25_index = build_bm25_index(policies)

    yield


app = FastAPI(
    title="Zomato Order Intelligence API",
    description="ETA prediction, cancellation risk and policy support.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def home():
    return {
        "message": "Welcome to Zomato Order Intelligence API",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    if eta_pipeline is None or cancel_pipeline is None:
        return {"status": "not_ready"}

    eta_features = list(
        eta_pipeline.named_steps["preprocessor"].get_feature_names_out()
    )
    cancel_features = list(
        cancel_pipeline.named_steps["preprocessor"].get_feature_names_out()
    )

    return {
        "status": "ready",
        "sklearn_version": sklearn.__version__,
        "models": {
            "eta": {
                "name": type(eta_pipeline.named_steps["model"]).__name__,
                "version": get_model_version(
                    eta_pipeline, "eta_pipeline.joblib"
                ),
                "features": eta_features,
            },
            "cancel_risk": {
                "name": type(cancel_pipeline.named_steps["model"]).__name__,
                "version": get_model_version(
                    cancel_pipeline, "cancel_pipeline.joblib"
                ),
                "features": cancel_features,
                "threshold": cancel_threshold,
            },
        },
    }


@app.post("/predict/eta")
def predict_eta(request: PredictionRequest):
    start = time.perf_counter()

    df = pd.DataFrame([request.model_dump()])

    prediction = float(eta_pipeline.predict(df)[0])

    latency_ms = (time.perf_counter() - start) * 1000
    version = get_model_version(eta_pipeline, "eta_pipeline.joblib")

    write_prediction_log(
        endpoint="/predict/eta",
        prediction={"eta_minutes": prediction},
        confidence=None,
        latency_ms=latency_ms,
        model_version=version,
    )

    return {
        "eta_minutes": prediction,
        "model_version": version,
    }


@app.post("/predict/cancel-risk")
def predict_cancel_risk(request: PredictionRequest):
    start = time.perf_counter()

    df = pd.DataFrame([request.model_dump()])

    probability = float(
        cancel_pipeline.predict_proba(df)[0][1]
    )

    flag = int(probability >= cancel_threshold)

    latency_ms = (time.perf_counter() - start) * 1000
    version = get_model_version(
        cancel_pipeline, "cancel_pipeline.joblib"
    )

    write_prediction_log(
        endpoint="/predict/cancel-risk",
        prediction={
            "cancel_probability": probability,
            "flag": flag,
        },
        confidence=probability,
        latency_ms=latency_ms,
        model_version=version,
    )

    return {
        "cancel_probability": probability,
        "flag": flag,
        "threshold": cancel_threshold,
        "model_version": version,
    }


@app.post("/support/ask")
def support_ask(request: SupportRequest):
    start = time.perf_counter()
    question = request.question

    input_result = check_input(question)

    guardrails = {
        "input_guard": input_result,
        "content_policy": None,
        "threshold_guard": None,
        "output_guard": None,
    }

    # Stage 1: prompt-injection protection.
    if input_result["blocked"]:
        result = {
            "answer": "I cannot process this request because it triggered a security guardrail.",
            "refused": True,
            "sources": [],
            "guardrail_decisions": guardrails,
        }

    else:
        # Stage 2: content policy.
        content_result = check_content(question)
        guardrails["content_policy"] = content_result

        if content_result["decision"] in ("BLOCK", "SUPPORT"):
            result = {
                "answer": content_result["response"],
                "refused": content_result["decision"] == "BLOCK",
                "sources": [],
                "guardrail_decisions": guardrails,
            }

        else:
            # Stage 3: retrieval and similarity threshold.
            rag_result = rag_answer(
                question=question,
                threshold=RAG_THRESHOLD,
                model=embedding_model,
                collection=collection,
                policies=policies,
                bm25_index=bm25_index,
            )

            accepted = bool(rag_result["accepted"])

            guardrails["threshold_guard"] = {
                "threshold": RAG_THRESHOLD,
                "similarity": rag_result["similarity"],
                "passed": accepted,
            }

            # Stage 4: output sanitization.
            safe_answer = sanitize_output(rag_result["answer"])

            guardrails["output_guard"] = {
                "sanitized": safe_answer != rag_result["answer"],
                "applied": True,
            }

            result = {
                "answer": safe_answer,
                "refused": not accepted,
                "sources": (
                    [rag_result["doc_id"]]
                    if accepted and rag_result["doc_id"]
                    else []
                ),
                "guardrail_decisions": guardrails,
            }

    latency_ms = (time.perf_counter() - start) * 1000

    write_prediction_log(
        endpoint="/support/ask",
        prediction={"refused": result["refused"]},
        confidence=None,
        latency_ms=latency_ms,
        model_version="partD-rag-v1",
    )

    return result
