"""Posters and plot summaries from TMDB. Optional: the app also works without a token."""

import json
import logging
from pathlib import Path
from typing import NamedTuple

import httpx

logger = logging.getLogger(__name__)

API_URL = "https://api.themoviedb.org/3"
IMAGE_URL = "https://image.tmdb.org/t/p"


class MovieExtras(NamedTuple):
    poster_path: str | None = None
    overview: str | None = None

    @property
    def poster_url(self) -> str | None:
        return f"{IMAGE_URL}/w342{self.poster_path}" if self.poster_path else None


class TmdbClient:
    def __init__(
        self, token: str, cache_dir: Path, transport: httpx.BaseTransport | None = None
    ) -> None:
        self._cache_dir = cache_dir
        self._http = httpx.Client(
            base_url=API_URL,
            headers={"Authorization": f"Bearer {token}"},
            timeout=10,
            transport=transport,
        )

    def extras(self, tmdb_id: int) -> MovieExtras:
        """Return what TMDB knows, or empty extras if it cannot be reached."""
        cached = self._cache_dir / f"{tmdb_id}.json"
        if cached.exists():
            return MovieExtras(**json.loads(cached.read_text(encoding="utf-8")))
        try:
            response = self._http.get(f"/movie/{tmdb_id}")
            if response.status_code != httpx.codes.NOT_FOUND:
                response.raise_for_status()
        except httpx.HTTPError as error:
            logger.warning("TMDB request for movie %s failed: %s", tmdb_id, error)
            return MovieExtras()  # Not cached, so that the next request tries again.

        details = response.json() if response.is_success else {}
        extras = MovieExtras(details.get("poster_path"), details.get("overview") or None)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        cached.write_text(json.dumps(extras._asdict()), encoding="utf-8")
        return extras
