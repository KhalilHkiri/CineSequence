import pytest

from cinesequence.store import KEPT_VERSIONS, LIVE, REJECTED, RETIRED, Store, with_driver


@pytest.fixture
def store(tmp_path):
    return Store(f"sqlite:///{tmp_path / 'test.db'}")


def shared(store):
    rows = store.shared_ratings().itertuples(index=False)
    return {(row.visitor_id, row.movieId): row.rating for row in rows}


def test_sharing_replaces_only_the_ratings_of_this_visitor(store):
    store.share_ratings("lina", {1: 5.0, 2: 3.0})
    store.share_ratings("ben", {1: 1.0})
    store.share_ratings("lina", {2: 4.0, 3: 2.0})
    assert shared(store) == {("lina", 2): 4.0, ("lina", 3): 2.0, ("ben", 1): 1.0}
    store.share_ratings("lina", {})
    assert shared(store) == {("ben", 1): 1.0}


def test_only_added_and_changed_ratings_are_new(store):
    store.share_ratings("lina", {1: 5.0, 2: 3.0})
    before = store.shared_ratings()["changed_at"].max()
    store.share_ratings("lina", {1: 5.0, 2: 4.0, 3: 1.0})
    store.share_ratings("ben", {1: 1.0})
    assert store.new_ratings(since=before) == (3, 2)
    assert store.new_ratings(since=0) == (4, 2)


def test_a_rejected_model_never_goes_live(store):
    first = store.add_model(b"one", data_until=0)
    store.add_model(None, data_until=5)
    assert store.live_model().version == first
    assert [model.status for model in store.models()] == [REJECTED, LIVE]


def test_going_back_to_an_older_version(store):
    first, second = store.add_model(b"one", data_until=0), store.add_model(b"two", data_until=1)
    store.make_live(first)
    assert {model.version: model.status for model in store.models()} == {
        first: LIVE,
        second: RETIRED,
    }
    assert store.artifact(first) == b"one"
    with pytest.raises(LookupError):
        store.make_live(99)
    assert store.live_model().version == first


def test_old_models_are_deleted_but_never_the_live_one(store):
    first = store.add_model(b"first", data_until=0)
    others = [store.add_model(b"next", data_until=0) for _ in range(KEPT_VERSIONS - 1)]
    store.make_live(first)
    store.add_model(None, data_until=0)
    assert store.artifact(first) == b"first"
    others += [store.add_model(b"next", data_until=0) for _ in range(2)]
    with pytest.raises(LookupError):
        store.artifact(first)
    assert store.artifact(others[-1]) == b"next"


@pytest.mark.parametrize(
    "url, expected",
    [
        ("postgresql://app:pw@host/app", "postgresql+psycopg://app:pw@host/app"),
        ("postgresql+psycopg://app:pw@host/app", "postgresql+psycopg://app:pw@host/app"),
        ("sqlite:///test.db", "sqlite:///test.db"),
    ],
)
def test_postgres_always_uses_our_driver(url, expected):
    assert with_driver(url) == expected
