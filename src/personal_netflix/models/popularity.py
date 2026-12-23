"""Baseline: recommend the most-rated movies the user has not rated yet."""

import pandas as pd


class PopularityRecommender:
    """Every later model offers the same fit/recommend methods, so all are evaluated alike."""

    def fit(self, train: pd.DataFrame) -> "PopularityRecommender":
        counts = train.groupby("movieId").size().rename("count").reset_index()
        ranked = counts.sort_values(["count", "movieId"], ascending=[False, True])
        self._ranking: list[int] = ranked["movieId"].tolist()
        self._seen: dict[int, set[int]] = train.groupby("userId")["movieId"].agg(set).to_dict()
        return self

    def recommend(self, user_id: int, k: int) -> list[int]:
        seen = self._seen.get(user_id, set())
        recommendations: list[int] = []
        for movie_id in self._ranking:
            if len(recommendations) == k:
                break
            if movie_id not in seen:
                recommendations.append(movie_id)
        return recommendations
