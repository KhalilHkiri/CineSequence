"""Compare the models. Run: uv run python -m personal_netflix.evaluation.evaluate [dataset]"""

import argparse
import time
from typing import Protocol

import pandas as pd

from personal_netflix.data.download import LARGE, SMALL, download
from personal_netflix.data.ratings import load_ratings
from personal_netflix.data.split import split_by_date, split_by_user_time
from personal_netflix.evaluation.metrics import ndcg_at_k, recall_at_k
from personal_netflix.models.item_knn import ItemKNNRecommender
from personal_netflix.models.matrix_factorisation import MatrixFactorisationRecommender
from personal_netflix.models.popularity import PopularityRecommender
from personal_netflix.models.sparse_item_knn import SparseItemKNNRecommender
from personal_netflix.models.sparse_matrix_factorisation import (
    SparseMatrixFactorisationRecommender,
)

LIKED_RATING = 4.0


class Recommender(Protocol):
    def recommend(self, user_id: int, k: int) -> list[int]: ...


def evaluate(model: Recommender, held_out: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """Score every user who liked at least one held-out movie.

    Returns:
        One row per user, with the user id as index and one column per metric. Take the mean of a
        column for the overall score, or subtract two results to compare models user by user.
    """
    liked = held_out[held_out["rating"] >= LIKED_RATING]
    relevant_by_user = liked.groupby("userId")["movieId"].agg(set)
    if relevant_by_user.empty:
        raise ValueError("No user liked any held-out movie, so there is nothing to score")

    scores = {}
    for user_id, relevant in relevant_by_user.items():
        recommended = model.recommend(user_id, k)
        scores[user_id] = {
            f"recall@{k}": recall_at_k(recommended, relevant, k),
            f"ndcg@{k}": ndcg_at_k(recommended, relevant, k),
        }
    return pd.DataFrame.from_dict(scores, orient="index").rename_axis("userId")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", choices=[SMALL, LARGE], default=SMALL)
    dataset = parser.parse_args().dataset
    ratings = load_ratings(download(dataset))

    # Compare models on validation. Test stays untouched until the final comparison.
    if dataset == LARGE:
        train, validation, _ = split_by_date(ratings, "2022-01-01", "2023-01-01")
        # The best of the settings we tried on validation.
        models = {
            "Popularity": PopularityRecommender(),
            "Item kNN": SparseItemKNNRecommender(n_neighbours=20),
            "MF on stars": SparseMatrixFactorisationRecommender(64, penalty=60),
            "MF on watched": SparseMatrixFactorisationRecommender(64, penalty=100, rating_weight=1),
        }
    else:
        # Too few users are active on both sides of a date, so each user gets their own cutoff.
        train, validation, _ = split_by_user_time(ratings)
        models = {
            "Popularity": PopularityRecommender(),
            "Item kNN": ItemKNNRecommender(),
            "MF on stars": MatrixFactorisationRecommender(),
        }
    del ratings

    scores = {}
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(train)
        fitted = time.perf_counter()
        scores[name] = evaluate(model, validation)
        done = time.perf_counter()
        print(f"{name}: fit {fitted - start:.0f} s, score {done - fitted:.0f} s")
    users = len(scores["Popularity"])
    print(f"\n{users} validation users")
    print(pd.DataFrame({name: table.mean() for name, table in scores.items()}).T.round(4))


if __name__ == "__main__":
    main()
