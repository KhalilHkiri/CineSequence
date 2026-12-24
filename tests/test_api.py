import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from personal_netflix.api.app import create_app
from personal_netflix.api.fetch_posters import fetch_all
from personal_netflix.api.tmdb import TmdbClient
from personal_netflix.data.catalogue import Catalogue, parse_title
from personal_netflix.models.item_knn import ItemKNNRecommender

LIKES = {1: [10, 20, 30], 2: [10, 20, 30], 3: [40, 50], 4: [40, 50]}


@pytest.fixture
def make_client():
    ratings = pd.DataFrame(
        [(user, movie, 5.0) for user, movies in LIKES.items() for movie in movies],
        columns=["userId", "movieId", "rating"],
    )
    movies = pd.DataFrame(
        {
            "movieId": [10, 20, 30, 40, 50],
            "title": ["Matrix, The (1999)", "Heat (1995)", "Alien (1979)", "Up (2009)", "Big"],
            "genres": ["Action|Sci-Fi", "Crime", "Sci-Fi", "Animation", "(no genres listed)"],
        }
    )
    links = pd.DataFrame({"movieId": [10, 20], "tmdbId": [603.0, None]})
    model = ItemKNNRecommender().fit(ratings)
    catalogue = Catalogue(movies, ratings, links)
    return lambda tmdb=None: TestClient(create_app(catalogue, model, tmdb))


def recommend(client: TestClient, *ratings: tuple[int, float]):
    body = {"ratings": [{"movie_id": movie, "rating": rating} for movie, rating in ratings]}
    return client.post("/api/recommendations", json=body)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Postman, The (Postino, Il) (1994)", ("The Postman", 1994)),
        ("Seven (a.k.a. Se7en) (1995)", ("Seven", 1995)),
        ("Babylon 5", ("Babylon 5", None)),
        ("Dangerous Liaisons (1988) ", ("Dangerous Liaisons", 1988)),
    ],
)
def test_parse_title(raw, expected):
    assert parse_title(raw) == expected


def test_new_visitor_gets_explained_recommendations(make_client):
    result = recommend(make_client(), (10, 5), (20, 4)).json()
    (pick,) = result["picks"]
    assert pick["movie"]["title"] == "Alien"
    assert {movie["id"] for movie in pick["because"]} == {10, 20}
    assert [row["liked"]["id"] for row in result["because_rows"]] == [10, 20]
    assert [movie["id"] for movie in result["because_rows"][0]["movies"]] == [30]


@pytest.mark.parametrize("ratings", [[], [(10, 2)], [(999, 5)]])
def test_nothing_to_recommend_without_a_known_liked_movie(make_client, ratings):
    assert recommend(make_client(), *ratings).json() == {"picks": [], "because_rows": []}


def test_invalid_rating_is_rejected(make_client):
    assert recommend(make_client(), (10, 6)).status_code == 422


def test_search_home_and_details(make_client):
    client = make_client()
    found = client.get("/api/movies", params={"q": "the MATRIX"}).json()
    assert [movie["id"] for movie in found] == [10]
    assert client.get("/api/home").json()["rows"][0]["title"] == "Popular with everyone"
    details = client.get("/api/movies/10").json()
    assert {movie["id"] for movie in details["similar"]} == {20, 30}
    assert client.get("/api/movies/999").status_code == 404
    assert client.get("/api/movies/10/poster").status_code == 404


def test_tmdb_poster_is_cached_and_failures_are_not(make_client, tmp_path):
    statuses = [500, 200]
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        status = statuses[len(requests) - 1]
        return httpx.Response(status, json={"poster_path": "/m.jpg", "overview": "Wake up."})

    tmdb = TmdbClient("token", tmp_path, httpx.MockTransport(respond))
    client = make_client(tmdb)
    assert client.get("/api/movies/10/poster").status_code == 404
    response = client.get("/api/movies/10/poster", follow_redirects=False)
    assert response.headers["location"] == "https://image.tmdb.org/t/p/w342/m.jpg"
    assert client.get("/api/movies/10").json()["overview"] == "Wake up."
    assert len(requests) == 2
    assert str(requests[0].url) == "https://api.themoviedb.org/3/movie/603"


def test_fetch_all_counts_results_and_retries_only_failures(tmp_path):
    answers = {
        1: httpx.Response(200, json={"poster_path": "/1.jpg", "overview": ""}),
        2: httpx.Response(404),
        3: httpx.Response(429),
    }
    requested = []

    def respond(request: httpx.Request) -> httpx.Response:
        movie = int(request.url.path.rsplit("/", 1)[1])
        requested.append(movie)
        return answers[movie]

    tmdb = TmdbClient("token", tmp_path, httpx.MockTransport(respond))
    assert fetch_all(tmdb, [1, 2, 3, 1]) == (1, 1, 1)
    requested.clear()
    answers[3] = httpx.Response(200, json={"poster_path": "/3.jpg"})
    assert fetch_all(tmdb, [1, 2, 3]) == (2, 1, 0)
    assert requested == [3]
