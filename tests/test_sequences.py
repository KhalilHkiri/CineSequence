import numpy as np
import pandas as pd
import pytest

from cinesequence.data.sequences import (
    PADDING,
    cut_into_pieces,
    input_and_target,
    training_examples,
    user_histories,
)


@pytest.mark.parametrize(
    ("history", "expected_input", "expected_target"),
    [
        ([12, 7, 31, 4, 19, 8], [12, 7, 31, 4, 19], [7, 31, 4, 19, 8]),  # Fits exactly
        ([12, 7, 31, 4], [0, 0, 12, 7, 31], [0, 0, 7, 31, 4]),  # Too short
        ([12, 7, 31, 4, 19], [0, 12, 7, 31, 4], [0, 7, 31, 4, 19]),  # Too short by one
        ([1, 2, 3, 4, 5, 6, 7, 8], [3, 4, 5, 6, 7], [4, 5, 6, 7, 8]),  # Too long
        ([12], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]),  # Nothing to guess
    ],
)
def test_input_and_target(history, expected_input, expected_target):
    inputs, targets = input_and_target(np.array(history), length=5)
    np.testing.assert_array_equal(inputs, expected_input)
    np.testing.assert_array_equal(targets, expected_target)


def test_input_and_target_are_arrays_of_the_same_type_as_the_history():
    history = np.array([12, 7, 31], dtype=np.int32)
    for result in input_and_target(history, length=5):
        assert isinstance(result, np.ndarray)
        assert result.dtype == history.dtype


@pytest.mark.parametrize(
    ("n_movies", "expected"),
    [
        (4, [[1, 2, 3, 4]]),  # Fits exactly
        (3, [[1, 2, 3]]),  # Short
        (7, [[1, 2, 3, 4], [4, 5, 6, 7]]),  # Two full pieces that share movie 4
        (8, [[1, 2], [2, 3, 4, 5], [5, 6, 7, 8]]),  # The oldest piece is shorter
        (5, [[1, 2], [2, 3, 4, 5]]),
        (1, []),  # Nothing to guess
        (0, []),
    ],
)
def test_cut_into_pieces(n_movies, expected):
    pieces = cut_into_pieces(np.arange(1, n_movies + 1), length=3)
    assert [piece.tolist() for piece in pieces] == expected


@pytest.mark.parametrize("n_movies", [2, 50, 51, 52, 100, 101, 102, 333])
def test_every_movie_but_the_first_is_guessed_once(n_movies):
    pieces = cut_into_pieces(np.arange(1, n_movies + 1), length=50)
    targets = np.concatenate([input_and_target(piece, 50)[1] for piece in pieces])
    assert targets[targets != 0].tolist() == list(range(2, n_movies + 1))


@pytest.fixture
def ratings():
    return pd.DataFrame(
        {
            "userId": [2, 1, 1, 2, 1, 3],
            "movieId": [50, 30, 10, 10, 99, 30],
            "rating": [5.0, 0.5, 3.0, 4.5, 1.0, 2.0],
            "timestamp": [5, 9, 3, 7, 4, 1],
        }
    )


def test_user_histories_are_numbered_and_in_order_of_time(ratings):
    histories = user_histories(ratings, movie_ids=np.array([10, 30, 50, 99]))
    assert {user: history.movies.tolist() for user, history in histories.items()} == {
        1: [1, 4, 2],
        2: [3, 1],
        3: [2],
    }


def test_user_histories_leave_out_unknown_movies(ratings):
    histories = user_histories(ratings, movie_ids=np.array([10, 30]))
    assert {user: history.movies.tolist() for user, history in histories.items()} == {
        1: [1, 2],
        2: [1],
        3: [2],
    }
    assert {user: history.stars.tolist() for user, history in histories.items()} == {
        1: [6, 1],
        2: [9],
        3: [4],
    }


def test_user_histories_keep_the_stars_next_to_their_movie(ratings):
    histories = user_histories(ratings, movie_ids=np.array([10, 30, 50, 99]))
    assert {user: history.stars.tolist() for user, history in histories.items()} == {
        1: [6, 2, 1],  # 3, 1 and 0.5 stars
        2: [10, 9],
        3: [4],
    }


def test_ratings_at_the_same_time_are_not_sorted_by_movie():
    movies = np.arange(1, 101)
    same_time = pd.DataFrame({"userId": 1, "movieId": movies, "rating": 3.0, "timestamp": 5})
    history = user_histories(same_time, movies)[1].movies
    assert history.tolist() != movies.tolist()
    assert sorted(history.tolist()) == movies.tolist()
    np.testing.assert_array_equal(history, user_histories(same_time, movies)[1].movies)


def test_training_examples(ratings):
    examples = training_examples(ratings, length=3)
    # User 3 has only one movie, so there is nothing to guess.
    assert examples.inputs.tolist() == [[0, 1, 4], [0, 0, 3]]
    assert examples.stars.tolist() == [[0, 6, 2], [0, 0, 10]]  # Those of the inputs
    assert examples.targets.tolist() == [[0, 4, 2], [0, 0, 1]]
    assert examples.movie_ids.tolist() == [10, 30, 50, 99]


def test_stars_stay_with_their_movie_in_long_histories():
    """Every movie gets its own stars, so one slip anywhere would show."""
    rng = np.random.default_rng(0)
    rows = [(user, movie) for user in range(5) for movie in rng.permutation(333)[: 60 * user + 1]]
    ratings = pd.DataFrame(rows, columns=["userId", "movieId"])
    ratings["rating"] = (ratings["movieId"] % 10 + 1) / 2
    ratings["timestamp"] = rng.integers(0, 50, len(ratings))  # Many ties
    examples = training_examples(ratings, length=50)
    real = examples.inputs != PADDING
    movie_ids = examples.movie_ids[examples.inputs[real] - 1]
    np.testing.assert_array_equal(examples.stars[real], movie_ids % 10 + 1)
    assert np.all(examples.stars[~real] == PADDING)


def test_only_liked_movies_are_targets():
    # One user: Harry Potter 5 stars, Alien 1, Shrek 4, Cats 2. The movies get the numbers 1 to 4.
    ratings = pd.DataFrame(
        {
            "userId": [1, 1, 1, 1],
            "movieId": [10, 20, 30, 40],
            "rating": [5.0, 1.0, 4.0, 2.0],
            "timestamp": [100, 200, 300, 400],
        }
    )
    examples = training_examples(ratings, length=4, only_liked=True)
    assert examples.inputs.tolist() == [[0, 1, 2, 3]]
    assert examples.stars.tolist() == [[0, 10, 2, 8]]
    assert examples.targets.tolist() == [[0, 0, 3, 0]]

    everything = training_examples(ratings, length=4)
    assert everything.targets.tolist() == [[0, 2, 3, 4]]
