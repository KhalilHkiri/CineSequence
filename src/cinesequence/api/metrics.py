"""Numbers for Prometheus. They are served on their own port, which is not public."""

import time

from fastapi import FastAPI, Request
from prometheus_client import Counter, Gauge, Histogram

from cinesequence.store import REJECTED, ModelInfo, NewRatings

REQUESTS = Counter("app_requests", "Answered requests", ["method", "route", "status"])
DURATION = Histogram(
    "app_request_duration_seconds",
    "Time to answer a request",
    ["route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
RECOMMENDATIONS = Counter(
    "app_recommendations",
    "Recommendation lists, by whether we found any movie",
    ["result"],
)
MODEL_VERSION = Gauge("model_version", "Version of the live model")
MODEL_TRAINED = Gauge("model_trained_timestamp_seconds", "When the live model was trained")
MODEL_RECALL = Gauge("model_recall_at_10", "Recall@10 of the live model in its last comparison")
MODEL_NDCG = Gauge("model_ndcg_at_10", "NDCG@10 of the live model in its last comparison")
MODELS_REJECTED = Gauge("models_rejected", "Trained models that were worse than the live one")
NEW_RATINGS = Gauge("shared_ratings_new", "Shared ratings since the last training")
NEW_VISITORS = Gauge("shared_ratings_new_visitors", "Visitors who shared these ratings")


def measure_requests(app: FastAPI) -> None:
    @app.middleware("http")
    async def measure(request: Request, call_next):
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            # The pattern instead of the address, or every movie would get its own numbers.
            route = getattr(request.scope.get("route"), "path", "static")
            REQUESTS.labels(request.method, route, status).inc()
            DURATION.labels(route).observe(time.perf_counter() - start)


def show_models(live: ModelInfo, models: list[ModelInfo], new: NewRatings) -> None:
    MODEL_VERSION.set(live.version)
    MODEL_TRAINED.set(live.created_at / 1_000_000)
    # The first model has no comparison yet.
    MODEL_RECALL.set(float("nan") if live.recall_at_10 is None else live.recall_at_10)
    MODEL_NDCG.set(float("nan") if live.ndcg_at_10 is None else live.ndcg_at_10)
    MODELS_REJECTED.set(sum(model.status == REJECTED for model in models))
    NEW_RATINGS.set(new.ratings)
    NEW_VISITORS.set(new.visitors)
