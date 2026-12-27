"""The model that answers requests. It switches to a new version without a restart."""

import logging
import threading
import time
from collections.abc import Mapping

from cinesequence.api import metrics
from cinesequence.models.item_knn import Recommendation
from cinesequence.models.sparse_item_knn import SparseItemKNNRecommender
from cinesequence.store import Store

logger = logging.getLogger(__name__)


class LiveModel:
    def __init__(self, store: Store) -> None:
        self._store = store
        self.version: int | None = None
        self.refresh()

    def refresh(self) -> None:
        """Load the live version if it changed, and update the numbers for Prometheus."""
        models = self._store.models()
        live = next(model for model in models if model.status == "live")
        if live.version != self.version:
            # Requests that are already running finish with the old model.
            self._model = SparseItemKNNRecommender.from_bytes(self._store.artifact(live.version))
            self.version = live.version
            logger.info("Now using version %d of the model", live.version)
        last_training = max(model.data_until for model in models)
        metrics.show_models(live, models, self._store.new_ratings(since=last_training))

    def keep_fresh(self, seconds: float) -> None:
        """Check for a new version in the background until the program ends."""

        def run() -> None:
            while True:
                time.sleep(seconds)
                try:
                    self.refresh()
                except Exception:
                    logger.exception("Could not check for a new model. Keeping the current one")

        threading.Thread(target=run, daemon=True).start()

    def recommend_for_ratings(self, ratings: Mapping[int, float], k: int) -> list[Recommendation]:
        return self._model.recommend_for_ratings(ratings, k)

    def similar_movies(self, movie_id: int, k: int) -> list[int]:
        return self._model.similar_movies(movie_id, k)
