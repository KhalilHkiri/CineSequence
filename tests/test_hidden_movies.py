import numpy as np
import pandas as pd

from cinesequence.data.hidden_movies import batches, hidden_chances, hide_one_movie, liked_movies

LIKED = np.array([4, 7, 9])


def test_hides_one_movie_and_shows_the_others():
    seen, hidden = hide_one_movie(LIKED, length=2, random=np.random.default_rng(0))
    assert sorted([*seen.tolist(), hidden]) == [4, 7, 9]


def test_fills_short_lists_with_padding():
    seen, hidden = hide_one_movie(LIKED, length=5, random=np.random.default_rng(0))
    assert sorted([*seen.tolist(), hidden]) == [0, 0, 0, 4, 7, 9]


def test_every_movie_gets_hidden_sometimes():
    random = np.random.default_rng(0)
    assert {int(hide_one_movie(LIKED, 5, random)[1]) for _ in range(100)} == {4, 7, 9}


def test_shows_a_random_selection_of_long_lists():
    liked, random = np.arange(1, 101), np.random.default_rng(0)
    ever_seen = set()
    for _ in range(200):
        seen, hidden = hide_one_movie(liked, 10, random)
        assert len(seen) == len(set(seen.tolist())) == 10  # No repeats
        assert 0 not in seen
        assert hidden not in seen
        ever_seen.update(seen.tolist())
    assert ever_seen == set(range(1, 101))


def test_the_same_random_numbers_give_the_same_result():
    first = hide_one_movie(LIKED, 5, np.random.default_rng(3))
    second = hide_one_movie(LIKED, 5, np.random.default_rng(3))
    assert first[0].tolist() == second[0].tolist()
    assert first[1] == second[1]


def test_the_list_of_liked_movies_is_not_changed():
    liked = LIKED.copy()
    hide_one_movie(liked, 5, np.random.default_rng(0))
    assert liked.tolist() == [4, 7, 9]


def test_only_movies_with_four_stars_or_more_are_liked():
    ratings = pd.DataFrame(
        {
            "userId": [1, 1, 1, 2],
            "movieId": [10, 20, 30, 20],
            "rating": [4.0, 3.5, 5.0, 1.0],
            "timestamp": [1, 2, 3, 4],
        }
    )
    liked = liked_movies(ratings, np.array([10, 20, 30]))
    assert {user: movies.tolist() for user, movies in liked.items()} == {1: [1, 3], 2: []}


def test_an_epoch_asks_every_user_with_two_liked_movies_once():
    # User i liked the movies 10i and 10i + 1. The last two users did not like enough.
    liked = [np.array([10 * i, 10 * i + 1]) for i in range(1, 6)] + [np.array([99]), np.array([])]
    epoch = list(batches(liked, batch_size=2, length=3, random=np.random.default_rng(0)))
    assert [seen.shape for seen, _ in epoch] == [(2, 3), (2, 3), (1, 3)]
    users = []
    for seen, hidden in epoch:
        for row, movie in zip(seen, hidden, strict=True):
            assert row[-1] // 10 == movie // 10  # Seen and hidden movie belong to the same user
            assert row[-1] != movie
            users.append(int(movie) // 10)
    assert sorted(users) == [1, 2, 3, 4, 5]


def test_chances_to_be_hidden():
    # The first user hides each movie half of the time, the second one a quarter of the time. The
    # third one is never asked, because they liked only one movie.
    liked = [np.array([1, 2]), np.array([1, 3, 4, 5]), np.array([6])]
    chances = hidden_chances(liked, n_movies=7)
    np.testing.assert_allclose(chances, np.array([0, 3, 2, 1, 1, 1, 0, 0]) / 8)
