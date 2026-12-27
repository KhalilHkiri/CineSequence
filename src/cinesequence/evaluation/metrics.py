"""Ranking metrics for one user's recommendation list."""

from collections.abc import Sequence
from math import log2


def recall_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    """Return the share of the relevant movies that appear in the first k recommendations.

    Args:
        recommended: Movie ids, best first, without duplicates. May hold more or fewer than k.
        relevant: Movie ids the user liked in the held-out data.
        k: How many recommendations count.

    Raises:
        ValueError: If relevant is empty or k is below 1, because the score is undefined.
    """
    _validate(relevant, k)
    hits = sum(movie in relevant for movie in recommended[:k])
    return hits / len(relevant)


def ndcg_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    """Return DCG@k divided by the best DCG@k possible for this user.

    A hit at rank i (the first rank is 1) is worth 1 / log2(i + 1).
    Arguments and errors are the same as for recall_at_k.
    """
    _validate(relevant, k)
    dcg = sum(_gain(i) for i, movie in enumerate(recommended[:k]) if movie in relevant)
    ideal_dcg = sum(_gain(i) for i in range(min(k, len(relevant))))
    return dcg / ideal_dcg


def _gain(index: int) -> float:
    """Return the value of a hit at a zero-based list index, so rank is index + 1."""
    return 1 / log2(index + 2)


def _validate(relevant: set[int], k: int) -> None:
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if not relevant:
        raise ValueError("relevant must not be empty")
