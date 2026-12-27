"""The web API. It serves the item kNN model and, once built, the frontend."""

import uuid
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from cinesequence.api import metrics
from cinesequence.api.live_model import LiveModel
from cinesequence.api.tmdb import TmdbClient
from cinesequence.data.catalogue import Catalogue
from cinesequence.models.item_knn import LIKED_RATING, ItemKNNRecommender
from cinesequence.store import Store

HOME_GENRES = ["Action", "Comedy", "Sci-Fi", "Drama", "Animation", "Thriller", "Romance", "Crime"]
ROW_LENGTH = 20
MAX_BECAUSE_ROWS = 3
MAX_SHARED_RATINGS = 200_000  # Protects the database if someone floods it.


class MovieOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    year: int | None
    genres: list[str]
    rating_average: float | None
    rating_count: int


class Row(BaseModel):
    title: str
    movies: list[MovieOut]


class Home(BaseModel):
    rows: list[Row]
    has_posters: bool
    can_share: bool


class MovieDetails(BaseModel):
    movie: MovieOut
    overview: str | None
    similar: list[MovieOut]


class Rating(BaseModel):
    movie_id: int
    rating: float = Field(ge=0.5, le=5)


class RecommendationRequest(BaseModel):
    ratings: list[Rating] = Field(max_length=2000)


class SharedRatings(RecommendationRequest):
    visitor_id: uuid.UUID


class Pick(BaseModel):
    movie: MovieOut
    because: list[MovieOut]


class BecauseRow(BaseModel):
    liked: MovieOut
    movies: list[MovieOut]


class Recommendations(BaseModel):
    picks: list[Pick]
    because_rows: list[BecauseRow]


def create_app(
    catalogue: Catalogue,
    model: ItemKNNRecommender | LiveModel,
    tmdb: TmdbClient | None = None,
    frontend: Path | None = None,
    store: Store | None = None,
) -> FastAPI:
    app = FastAPI(title="CineSequence")
    metrics.measure_requests(app)

    def movies_out(movie_ids: list[int]) -> list[MovieOut]:
        return [MovieOut.model_validate(movie) for movie in catalogue.get_many(movie_ids)]

    @app.get("/api/home")
    def home() -> Home:
        rows = [("Popular with everyone", catalogue.popular(ROW_LENGTH))]
        rows += [(genre, catalogue.popular(ROW_LENGTH, genre)) for genre in HOME_GENRES]
        return Home(
            rows=[
                Row(title=title, movies=[MovieOut.model_validate(movie) for movie in movies])
                for title, movies in rows
                if movies
            ],
            has_posters=tmdb is not None,
            can_share=store is not None,
        )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/movies")
    def search(q: Annotated[str, Query(min_length=1, max_length=100)]) -> list[MovieOut]:
        return [MovieOut.model_validate(movie) for movie in catalogue.search(q, limit=40)]

    @app.get("/api/movies/{movie_id}")
    def details(movie_id: int) -> MovieDetails:
        movie = catalogue.get(movie_id)
        if movie is None:
            raise HTTPException(404, "Movie not found")
        extras = tmdb.extras(movie.tmdb_id) if tmdb and movie.tmdb_id else None
        return MovieDetails(
            movie=MovieOut.model_validate(movie),
            overview=extras.overview if extras else None,
            similar=movies_out(model.similar_movies(movie_id, 8)),
        )

    @app.get("/api/movies/{movie_id}/poster")
    def poster(movie_id: int) -> RedirectResponse:
        movie = catalogue.get(movie_id)
        extras = tmdb.extras(movie.tmdb_id) if tmdb and movie and movie.tmdb_id else None
        if extras is None or extras.poster_url is None:
            raise HTTPException(404, "No poster available")
        return RedirectResponse(extras.poster_url, headers={"Cache-Control": "max-age=86400"})

    @app.post("/api/recommendations")
    def recommend(request: RecommendationRequest) -> Recommendations:
        ratings = {item.movie_id: item.rating for item in request.ratings}
        picks = [
            Pick(movie=MovieOut.model_validate(movie), because=movies_out(result.because))
            for result in model.recommend_for_ratings(ratings, ROW_LENGTH)
            if (movie := catalogue.get(result.movie_id))
        ]

        # Best rated first. The client sends the newest rating first, which decides ties.
        liked = [movie_id for movie_id, rating in ratings.items() if rating >= LIKED_RATING]
        liked.sort(key=lambda movie_id: -ratings[movie_id])
        because_rows = []
        for liked_movie in movies_out(liked[:MAX_BECAUSE_ROWS]):
            similar = model.similar_movies(liked_movie.id, ROW_LENGTH)
            unseen = movies_out([movie_id for movie_id in similar if movie_id not in ratings])
            if unseen:
                because_rows.append(BecauseRow(liked=liked_movie, movies=unseen))
        metrics.RECOMMENDATIONS.labels("found" if picks else "empty").inc()
        return Recommendations(picks=picks, because_rows=because_rows)

    @app.put("/api/shared-ratings", status_code=204)
    def share(shared: SharedRatings) -> None:
        """Replace the ratings a visitor shares for training. An empty list deletes them."""
        if store is None:
            raise HTTPException(404, "Sharing is not available")
        ratings = {
            item.movie_id: item.rating for item in shared.ratings if catalogue.get(item.movie_id)
        }
        if ratings and store.new_ratings(since=0).ratings >= MAX_SHARED_RATINGS:
            raise HTTPException(503, "We cannot store more ratings at the moment")
        store.share_ratings(str(shared.visitor_id), ratings)

    if frontend and frontend.exists():
        app.mount("/", StaticFiles(directory=frontend, html=True))
    return app
