"""Look up the poster of every movie. Run: uv run python -m personal_netflix.api.fetch_posters"""

import os
import sys
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor

import httpx
import pandas as pd
from dotenv import load_dotenv

from personal_netflix.api.tmdb import TmdbClient
from personal_netflix.data.download import DATA_DIR, download

WORKERS = 4  # Stays within TMDB's limit of roughly 40 requests per second.


def fetch_all(tmdb: TmdbClient, tmdb_ids: Iterable[int]) -> tuple[int, int, int]:
    """Look up every movie not cached yet and return (with poster, without poster, failed)."""
    ids = sorted(set(tmdb_ids))
    missing = [tmdb_id for tmdb_id in ids if not tmdb.is_cached(tmdb_id)]
    with ThreadPoolExecutor(WORKERS) as pool:
        for done, _ in enumerate(pool.map(tmdb.extras, missing), start=1):
            if done % 500 == 0:
                print(f"{done} of {len(missing)} movies looked up", flush=True)

    cached = [tmdb_id for tmdb_id in ids if tmdb.is_cached(tmdb_id)]
    with_poster = sum(tmdb.extras(tmdb_id).poster_path is not None for tmdb_id in cached)
    return with_poster, len(cached) - with_poster, len(ids) - len(cached)


def main() -> None:
    load_dotenv(DATA_DIR.parent / ".env")
    token = os.getenv("TMDB_READ_ACCESS_TOKEN")
    if not token:
        sys.exit("TMDB_READ_ACCESS_TOKEN is missing. See .env.example.")
    tmdb = TmdbClient(token, DATA_DIR / "tmdb")
    try:
        tmdb.check_token()
    except httpx.HTTPError as error:
        sys.exit(f"TMDB did not accept the request, so check the token and connection: {error}")

    links = pd.read_csv(download() / "links.csv")
    found, without, failed = fetch_all(tmdb, links["tmdbId"].dropna().astype(int))
    print(f"{found} movies with a poster, {without} without one, {failed} failed")
    if failed:
        sys.exit("Run the command again to retry the failed ones.")


if __name__ == "__main__":
    main()
