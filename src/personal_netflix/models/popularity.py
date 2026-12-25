"""Baseline: recommend the most-rated movies the user has not rated yet."""

import numpy as np
import pandas as pd


class PopularityRecommender:
    """Every later model offers the same fit/recommend methods, so all are evaluated alike."""

    def fit(self, train: pd.DataFrame) -> "PopularityRecommender":
        counts = train.groupby("movieId").size().rename("count").reset_index()
        ranked = counts.sort_values(["count", "movieId"], ascending=[False, True])
        self._ranking: list[int] = ranked["movieId"].tolist()
        # Arrays, because sets for millions of ratings would need gigabytes of memory.
        by_user = train[["userId", "movieId"]].sort_values("userId")
        users, starts = np.unique(by_user["userId"], return_index=True)
        self._seen = dict(
            zip(users.tolist(), np.split(by_user["movieId"].to_numpy(), starts[1:]), strict=True)
        )
        return self

    def recommend(self, user_id: int, k: int) -> list[int]:
        seen = set(self._seen[user_id].tolist()) if user_id in self._seen else set()
        recommendations: list[int] = []
        for movie_id in self._ranking:
            if len(recommendations) == k:
                break
            if movie_id not in seen:
                recommendations.append(movie_id)
        return recommendations
