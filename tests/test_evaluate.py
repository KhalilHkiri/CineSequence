import pandas as pd
import pytest

from personal_netflix.evaluation.evaluate import evaluate
from personal_netflix.evaluation.tune_knn import compare_users


class AlwaysTheSame:
    def recommend(self, user_id: int, k: int) -> list[int]:
        return [10, 20][:k]


def test_evaluate_scores_each_user_who_liked_something():
    held_out = pd.DataFrame(
        {"userId": [7, 7, 8, 9], "movieId": [10, 99, 99, 10], "rating": [5.0, 4.0, 4.0, 2.0]}
    )
    scores = evaluate(AlwaysTheSame(), held_out, k=2)
    assert scores["recall@2"].to_dict() == {7: 0.5, 8: 0.0}  # User 9 liked nothing.
    assert list(scores.columns) == ["recall@2", "ndcg@2"]


def test_evaluate_needs_a_liked_movie():
    held_out = pd.DataFrame({"userId": [1], "movieId": [10], "rating": [2.0]})
    with pytest.raises(ValueError):
        evaluate(AlwaysTheSame(), held_out)


def test_compare_users_matches_users_by_id():
    baseline = pd.Series({1: 0.0, 2: 0.5, 3: 1.0})
    challenger = pd.Series({3: 1.0, 2: 0.0, 1: 0.5})
    assert compare_users(baseline, challenger) == (1, 1, 1, 1.0)


def test_sign_test_p_value():
    # Five wins and no loss: 2 * (1/2)^5.
    result = compare_users(pd.Series([0.0] * 5), pd.Series([1.0] * 5))
    assert result.p_value == pytest.approx(0.0625)
