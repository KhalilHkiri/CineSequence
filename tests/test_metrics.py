import math

import pytest

from personal_netflix.evaluation.metrics import ndcg_at_k, recall_at_k


def test_recall_is_the_share_of_relevant_movies_found():
    assert recall_at_k([10, 20, 30, 40, 50], {10, 30, 99}, k=5) == pytest.approx(2 / 3)


def test_recall_ignores_hits_after_k():
    assert recall_at_k([10, 20, 30], {30}, k=2) == 0


def test_recall_divides_by_all_relevant_movies_not_k():
    assert recall_at_k([1, 2], {1, 2, 3, 4}, k=2) == pytest.approx(0.5)


def test_recall_does_not_depend_on_order():
    assert recall_at_k([1, 8, 9], {1}, k=3) == recall_at_k([8, 9, 1], {1}, k=3) == 1


def test_ndcg_worked_example():
    # Hits at ranks 1 and 3. The ideal list has its three hits at ranks 1, 2 and 3.
    dcg = 1 + 1 / 2
    ideal = 1 + 1 / math.log2(3) + 1 / 2
    assert ndcg_at_k([10, 20, 30, 40, 50], {10, 30, 99}, k=5) == pytest.approx(dcg / ideal)


def test_ndcg_rewards_earlier_hits():
    assert ndcg_at_k([1, 8, 9], {1}, k=3) == pytest.approx(1)
    assert ndcg_at_k([8, 9, 1], {1}, k=3) == pytest.approx(0.5)


def test_ndcg_is_one_for_a_perfect_list_with_more_relevant_movies_than_k():
    assert ndcg_at_k([1, 2], {1, 2, 3, 4}, k=2) == pytest.approx(1)


def test_ndcg_ignores_hits_after_k():
    assert ndcg_at_k([10, 20, 30], {30}, k=2) == 0


@pytest.mark.parametrize("metric", [recall_at_k, ndcg_at_k])
def test_fewer_recommendations_than_k(metric):
    assert metric([1], {1}, k=10) == pytest.approx(1)
    assert metric([], {1}, k=10) == 0


@pytest.mark.parametrize("metric", [recall_at_k, ndcg_at_k])
@pytest.mark.parametrize(("relevant", "k"), [(set(), 5), ({1}, 0), ({1}, -1)])
def test_undefined_scores_raise(metric, relevant, k):
    with pytest.raises(ValueError):
        metric([1, 2], relevant, k)
