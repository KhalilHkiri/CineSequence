"""Train on all ratings and start the app. Run: uv run python -m personal_netflix.api"""

import os

import pandas as pd
import uvicorn
from dotenv import load_dotenv

from personal_netflix.api.app import create_app
from personal_netflix.api.tmdb import TmdbClient
from personal_netflix.data.catalogue import Catalogue
from personal_netflix.data.download import DATA_DIR, download
from personal_netflix.models.item_knn import ItemKNNRecommender

ROOT = DATA_DIR.parent


def main() -> None:
    load_dotenv(ROOT / ".env")
    folder = download()
    ratings = pd.read_csv(folder / "ratings.csv")
    print("Training item kNN on all ratings ...")
    # The settings were chosen with the time split. For real use, no rating is held back.
    model = ItemKNNRecommender().fit(ratings)

    token = os.getenv("TMDB_READ_ACCESS_TOKEN")
    app = create_app(
        catalogue=Catalogue.load(folder, ratings),
        model=model,
        tmdb=TmdbClient(token, DATA_DIR / "tmdb") if token else None,
        frontend=ROOT / "frontend" / "dist",
    )
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8000")))


if __name__ == "__main__":
    main()
