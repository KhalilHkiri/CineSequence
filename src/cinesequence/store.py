"""The database: ratings that visitors chose to share, and every version of the model."""

import time
from collections.abc import Mapping
from typing import NamedTuple

import pandas as pd
import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError

LIVE, RETIRED, REJECTED = "live", "retired", "rejected"
KEPT_VERSIONS = 5  # Older versions keep their scores, but not the model itself.

_tables = sa.MetaData()
_ratings = sa.Table(
    "shared_ratings",
    _tables,
    sa.Column("visitor_id", sa.String(36), primary_key=True),
    sa.Column("movie_id", sa.Integer, primary_key=True),
    sa.Column("rating", sa.Float, nullable=False),
    sa.Column("changed_at", sa.BigInteger, nullable=False, index=True),  # Microseconds since 1970
)
_models = sa.Table(
    "models",
    _tables,
    sa.Column("version", sa.Integer, primary_key=True),
    sa.Column("status", sa.String(10), nullable=False),
    sa.Column("created_at", sa.BigInteger, nullable=False),
    sa.Column("data_until", sa.BigInteger, nullable=False),
    sa.Column("n_shared_ratings", sa.Integer, nullable=False),
    sa.Column("recall_at_10", sa.Float),
    sa.Column("ndcg_at_10", sa.Float),
    sa.Column("artifact", sa.LargeBinary),
)


class ModelInfo(NamedTuple):
    version: int
    status: str
    created_at: int
    data_until: int  # The model knows shared ratings up to this moment.
    n_shared_ratings: int
    recall_at_10: float | None
    ndcg_at_10: float | None


class NewRatings(NamedTuple):
    ratings: int
    visitors: int


def now() -> int:
    return time.time_ns() // 1000


def with_driver(url: str) -> str:
    """Hosted databases show addresses without the driver that SQLAlchemy should use."""
    return url.replace("postgresql://", "postgresql+psycopg://", 1)


class Store:
    def __init__(self, url: str) -> None:
        self._engine = sa.create_engine(with_driver(url), pool_pre_ping=True)
        _tables.create_all(self._engine)

    def share_ratings(self, visitor_id: str, ratings: Mapping[int, float]) -> None:
        """Make these the only ratings of the visitor. An empty mapping deletes all of them."""
        try:
            self._replace(visitor_id, ratings)
        except IntegrityError:  # Two requests of one visitor at the same time: the last one wins.
            self._replace(visitor_id, ratings)

    def _replace(self, visitor_id: str, ratings: Mapping[int, float]) -> None:
        mine = _ratings.c.visitor_id == visitor_id
        with self._engine.begin() as db:
            saved = dict(
                db.execute(sa.select(_ratings.c.movie_id, _ratings.c.rating).where(mine)).all()
            )
            # Unchanged ratings keep their time, so that they do not count as new again.
            outdated = [movie for movie in saved if ratings.get(movie) != saved[movie]]
            changed = [movie for movie in ratings if ratings[movie] != saved.get(movie)]
            if outdated:
                db.execute(sa.delete(_ratings).where(mine, _ratings.c.movie_id.in_(outdated)))
            if changed:
                rows = [
                    {
                        "visitor_id": visitor_id,
                        "movie_id": movie,
                        "rating": ratings[movie],
                        "changed_at": now(),
                    }
                    for movie in changed
                ]
                db.execute(sa.insert(_ratings), rows)

    def shared_ratings(self) -> pd.DataFrame:
        """Return visitor_id, movieId, rating and changed_at of every shared rating."""
        with self._engine.connect() as db:
            rows = db.execute(sa.select(_ratings).order_by(_ratings.c.changed_at)).all()
        return pd.DataFrame(rows, columns=["visitor_id", "movieId", "rating", "changed_at"])

    def new_ratings(self, since: int) -> NewRatings:
        """Count the shared ratings that were added or changed after a moment."""
        query = sa.select(sa.func.count(), sa.func.count(_ratings.c.visitor_id.distinct()))
        # int, because databases do not understand the number types of pandas.
        query = query.where(_ratings.c.changed_at > int(since))
        with self._engine.connect() as db:
            return NewRatings(*db.execute(query).one())

    def add_model(
        self,
        artifact: bytes | None,
        data_until: int,
        n_shared_ratings: int = 0,
        recall_at_10: float | None = None,
        ndcg_at_10: float | None = None,
    ) -> int:
        """Save a new version and make it live. Without an artifact, it is saved as rejected."""
        with self._engine.begin() as db:
            if artifact is not None:
                self._retire_live(db)
            version = db.execute(
                sa.insert(_models).values(
                    status=REJECTED if artifact is None else LIVE,
                    created_at=now(),
                    data_until=data_until,
                    n_shared_ratings=n_shared_ratings,
                    recall_at_10=recall_at_10,
                    ndcg_at_10=ndcg_at_10,
                    artifact=artifact,
                )
            ).inserted_primary_key[0]
            kept = (
                sa.select(_models.c.version)
                .where(_models.c.artifact.is_not(None))
                .order_by(_models.c.version.desc())
                .limit(KEPT_VERSIONS)
            )
            old = _models.c.version.not_in(db.scalars(kept).all())
            db.execute(
                sa.update(_models).where(old, _models.c.status != LIVE).values(artifact=None)
            )
        return version

    def models(self) -> list[ModelInfo]:
        """Return every version, newest first."""
        columns = [_models.c[name] for name in ModelInfo._fields]
        with self._engine.connect() as db:
            rows = db.execute(sa.select(*columns).order_by(_models.c.version.desc())).all()
        return [ModelInfo(*row) for row in rows]

    def live_model(self) -> ModelInfo | None:
        return next((model for model in self.models() if model.status == LIVE), None)

    def artifact(self, version: int) -> bytes:
        with self._engine.connect() as db:
            found = db.scalar(sa.select(_models.c.artifact).where(_models.c.version == version))
        if found is None:
            raise LookupError(f"Version {version} is not stored")
        return found

    def make_live(self, version: int) -> None:
        """Go back to an older version that is still stored."""
        self.artifact(version)
        with self._engine.begin() as db:
            self._retire_live(db)
            db.execute(sa.update(_models).where(_models.c.version == version).values(status=LIVE))

    def _retire_live(self, db: sa.Connection) -> None:
        db.execute(sa.update(_models).where(_models.c.status == LIVE).values(status=RETIRED))
