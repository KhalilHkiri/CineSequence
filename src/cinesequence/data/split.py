"""Split ratings into train, validation and test sets by time."""

from typing import NamedTuple

import pandas as pd


class Split(NamedTuple):
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def split_by_user_time(
    ratings: pd.DataFrame, validation_fraction: float = 0.1, test_fraction: float = 0.2
) -> Split:
    """Give each user's latest ratings to test, the ones before to validation, the rest to train.

    Every user keeps a history, so every user can be evaluated. The cost is a mild leak: one
    user's training period can overlap another user's test period, so a model may learn from
    ratings that were made later. A single global cutoff date avoids that, but leaves only about
    28 usable users in ml-latest-small. Revisit this when moving to a larger dataset.
    """
    if min(validation_fraction, test_fraction) <= 0 or validation_fraction + test_fraction >= 1:
        raise ValueError("Fractions must be positive and sum to less than 1")

    # movieId breaks timestamp ties, which makes the split reproducible.
    ordered = ratings.sort_values(["userId", "timestamp", "movieId"], ignore_index=True)
    by_user = ordered.groupby("userId")
    position = by_user.cumcount()
    size = by_user["movieId"].transform("size")

    validation_start = (size * (1 - validation_fraction - test_fraction)).round()
    test_start = (size * (1 - test_fraction)).round()
    in_train = position < validation_start
    in_test = position >= test_start
    return Split(ordered[in_train], ordered[~in_train & ~in_test], ordered[in_test])


def split_by_date(
    ratings: pd.DataFrame, validation_start: str, test_start: str, min_history: int = 5
) -> Split:
    """Train on everything before one date, validate up to the next and test on the rest.

    This is how a live system works: it only knows the past. No training rating is newer than a
    held-out one. Held-out ratings are kept only for users with at least min_history earlier
    ratings, because none of the models can personalise for people they know nothing about.
    """
    first, second = (int(pd.Timestamp(day).timestamp()) for day in (validation_start, test_start))
    if first >= second:
        raise ValueError("Validation must start before test")

    time = ratings["timestamp"]

    def known_users(held_out: pd.DataFrame, start: int) -> pd.DataFrame:
        history = ratings.loc[time < start, "userId"].value_counts()
        return held_out[held_out["userId"].isin(history.index[history >= min_history])]

    return Split(
        ratings[time < first],
        known_users(ratings[(time >= first) & (time < second)], first),
        known_users(ratings[time >= second], second),
    )
