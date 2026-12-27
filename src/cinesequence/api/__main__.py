"""Train on all ratings and start the app. Run: uv run python -m cinesequence.api"""

import logging
import os

import pandas as pd
import uvicorn
from dotenv import load_dotenv
from prometheus_client import start_http_server

from cinesequence.api.app import create_app
from cinesequence.api.live_model import LiveModel
from cinesequence.api.tmdb import TmdbClient
from cinesequence.data.catalogue import Catalogue
from cinesequence.data.download import DATA_DIR, download
from cinesequence.models.item_knn import ItemKNNRecommender
from cinesequence.store import Store
from cinesequence.training.retrain import train_first_model

ROOT = DATA_DIR.parent
SECONDS_BETWEEN_CHECKS = 30  # For a new version of the model


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    load_dotenv(ROOT / ".env")
    folder = download()
    ratings = pd.read_csv(folder / "ratings.csv")
    # The settings were chosen with the time split. For real use, no rating is held back.
    if url := os.getenv("DATABASE_URL"):
        store = Store(url)
        if store.live_model() is None:
            train_first_model(store, ratings)
        model = LiveModel(store)
        model.keep_fresh(SECONDS_BETWEEN_CHECKS)
    else:
        print("Training item kNN on all ratings ...")
        store, model = None, ItemKNNRecommender().fit(ratings)

    token = os.getenv("TMDB_READ_ACCESS_TOKEN")
    app = create_app(
        catalogue=Catalogue.load(folder, ratings),
        model=model,
        tmdb=TmdbClient(token, DATA_DIR / "tmdb") if token else None,
        frontend=ROOT / "frontend" / "dist",
        store=store,
    )
    if metrics_port := os.getenv("METRICS_PORT"):
        start_http_server(int(metrics_port))
    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))


if __name__ == "__main__":
    main()
