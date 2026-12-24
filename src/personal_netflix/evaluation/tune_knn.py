"""Compare numbers of neighbours. Run: uv run python -m personal_netflix.evaluation.tune_knn"""

from math import comb
from typing import NamedTuple

import pandas as pd

from personal_netflix.data.download import download
from personal_netflix.data.split import split_by_user_time
from personal_netflix.evaluation.evaluate import evaluate
from personal_netflix.models.item_knn import ItemKNNRecommender

# The gaps grow because one extra neighbour matters less the more there are. 7534 means all.
NEIGHBOURS = [1, 2, 5, 10, 20, 50, 100, 500, 2000, 7534]
BASELINE, CHALLENGER = 20, 2000


class Comparison(NamedTuple):
    better: int
    worse: int
    tie: int
    p_value: float


def compare_users(baseline: pd.Series, challenger: pd.Series) -> Comparison:
    """Count the users for whom the challenger scores better or worse than the baseline.

    The p-value comes from a two-sided sign test: if both were equally good, how often would the
    users who are not tied split at least this unevenly by chance?
    """
    difference = challenger - baseline  # pandas matches the users by their id.
    better, worse = int((difference > 0).sum()), int((difference < 0).sum())
    decided = better + worse
    at_least_this_many = sum(comb(decided, i) for i in range(max(better, worse), decided + 1))
    p_value = min(1.0, 2 * at_least_this_many / 2**decided)
    return Comparison(better, worse, len(difference) - decided, p_value)


def main() -> None:
    split = split_by_user_time(pd.read_csv(download() / "ratings.csv"))
    results = {}
    for n_neighbours in NEIGHBOURS:
        model = ItemKNNRecommender(n_neighbours=n_neighbours).fit(split.train)
        results[n_neighbours] = evaluate(model, split.validation)

    averages = pd.DataFrame({n: scores.mean() for n, scores in results.items()}).T
    print(averages.rename_axis("neighbours").round(4))

    print(f"\n{CHALLENGER} neighbours compared with {BASELINE}, user by user:")
    baseline, challenger = results[BASELINE], results[CHALLENGER]
    comparisons = {
        metric: compare_users(baseline[metric], challenger[metric]) for metric in baseline
    }
    print(pd.DataFrame(comparisons, index=Comparison._fields).T.round(3))


if __name__ == "__main__":
    main()
