import pandas as pd
import pytest

from personal_netflix.data.split import split_by_date, split_by_user_time
from personal_netflix.models.popularity import PopularityRecommender


@pytest.fixture
def ratings() -> pd.DataFrame:
    rows = [(user, movie, 4.0, 100 - movie) for user in (1, 2) for movie in range(10)]
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])


def test_split_uses_every_rating_exactly_once(ratings):
    combined = pd.concat(split_by_user_time(ratings))
    assert len(combined) == len(ratings)
    assert not combined.duplicated(["userId", "movieId"]).any()


def test_split_keeps_each_users_future_out_of_training(ratings):
    split = split_by_user_time(ratings)
    assert [len(part) for part in split] == [14, 2, 4]
    for user in (1, 2):
        train, validation, test = (part[part["userId"] == user]["timestamp"] for part in split)
        assert train.max() < validation.min()
        assert validation.max() < test.min()


def test_split_does_not_depend_on_row_order(ratings):
    shuffled = ratings.sample(frac=1, random_state=0)
    pd.testing.assert_frame_equal(
        split_by_user_time(ratings).test, split_by_user_time(shuffled).test
    )


def test_split_rejects_fractions_that_leave_no_training_data(ratings):
    with pytest.raises(ValueError):
        split_by_user_time(ratings, validation_fraction=0.5, test_fraction=0.5)


def test_split_by_date_trains_on_the_past_only():
    days = pd.to_datetime(["2020-01-01", "2020-06-01", "2021-03-01", "2022-03-01"])
    seconds = (days - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
    rows = [(1, movie, 4.0, second) for movie, second in enumerate(seconds)]
    rows += [(2, 0, 4.0, seconds[2]), (2, 1, 4.0, seconds[3])]  # New in 2021
    ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])

    split = split_by_date(ratings, "2021-01-01", "2022-01-01", min_history=2)
    assert split.train["movieId"].tolist() == [0, 1]
    assert split.validation[["userId", "movieId"]].values.tolist() == [[1, 2]]
    assert split.test[["userId", "movieId"]].values.tolist() == [[1, 3]]
    with pytest.raises(ValueError):
        split_by_date(ratings, "2022-01-01", "2021-01-01")


def test_popularity_ranks_by_count_and_skips_seen_movies():
    train = pd.DataFrame({"userId": [1, 2, 3, 1, 2, 3], "movieId": [7, 7, 7, 8, 8, 9]})
    model = PopularityRecommender().fit(train)
    assert model.recommend(user_id=99, k=2) == [7, 8]
    assert model.recommend(user_id=3, k=5) == [8]
