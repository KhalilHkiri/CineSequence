"""Movie details for display: clean titles, genres and rating statistics."""

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ARTICLES = "The|A|An|Il|La|Le|Les|El|Los|Las|Das|Der|Die|L'"


@dataclass(frozen=True)
class Movie:
    id: int
    title: str
    year: int | None
    genres: list[str]
    rating_average: float | None
    rating_count: int
    tmdb_id: int | None


def parse_title(raw: str) -> tuple[str, int | None]:
    """Turn 'Postman, The (Postino, Il) (1994)' into ('The Postman', 1994)."""
    title, year = raw.strip(), None
    if match := re.search(r"\s*\((\d{4})(?:[-–]\d{0,4})?\)$", title):
        title, year = title[: match.start()], int(match[1])
    # Drop alternative titles in brackets, unless nothing else would remain.
    title = re.sub(r"\s+\([^()]*\)", "", title).strip() or title
    if match := re.fullmatch(rf"(.+), ({ARTICLES})", title):
        separator = "" if match[2].endswith("'") else " "
        title = f"{match[2]}{separator}{match[1]}"
    return title, year


class Catalogue:
    def __init__(self, movies: pd.DataFrame, ratings: pd.DataFrame, links: pd.DataFrame) -> None:
        stats = ratings.groupby("movieId")["rating"].agg(["mean", "size"])
        tmdb_ids = links.dropna(subset="tmdbId").set_index("movieId")["tmdbId"].astype(int)

        self._movies: dict[int, Movie] = {}
        self._search_text: dict[int, str] = {}
        for movie_id, raw_title, genres in movies[["movieId", "title", "genres"]].itertuples(
            index=False
        ):
            title, year = parse_title(raw_title)
            rated = movie_id in stats.index
            self._movies[movie_id] = Movie(
                id=movie_id,
                title=title,
                year=year,
                genres=[] if genres == "(no genres listed)" else genres.split("|"),
                rating_average=round(float(stats.at[movie_id, "mean"]), 1) if rated else None,
                rating_count=int(stats.at[movie_id, "size"]) if rated else 0,
                tmdb_id=int(tmdb_ids[movie_id]) if movie_id in tmdb_ids.index else None,
            )
            # The raw title is included so that alternative titles can be found too.
            self._search_text[movie_id] = f"{title} {raw_title}".casefold()
        self._by_popularity = sorted(self._movies.values(), key=lambda m: (-m.rating_count, m.id))

    @classmethod
    def load(cls, folder: Path, ratings: pd.DataFrame) -> "Catalogue":
        return cls(pd.read_csv(folder / "movies.csv"), ratings, pd.read_csv(folder / "links.csv"))

    def get(self, movie_id: int) -> Movie | None:
        return self._movies.get(movie_id)

    def get_many(self, movie_ids: list[int]) -> list[Movie]:
        return [self._movies[movie_id] for movie_id in movie_ids if movie_id in self._movies]

    def popular(self, limit: int, genre: str | None = None) -> list[Movie]:
        matches = (m for m in self._by_popularity if genre is None or genre in m.genres)
        return [movie for movie, _ in zip(matches, range(limit), strict=False)]

    def search(self, query: str, limit: int) -> list[Movie]:
        """Find movies containing every word, titles starting with the query first."""
        query = query.casefold().strip()
        words = query.split()
        if not words:
            return []
        matches = [
            movie
            for movie in self._by_popularity
            if all(word in self._search_text[movie.id] for word in words)
        ]
        matches.sort(key=lambda movie: not movie.title.casefold().startswith(query))
        return matches[:limit]
