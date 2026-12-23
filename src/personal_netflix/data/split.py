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
