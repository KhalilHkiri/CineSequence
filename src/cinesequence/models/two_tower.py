"""A two-tower model: one network describes users, the other one describes movies."""

import torch
from torch import nn

from cinesequence.data.sequences import PADDING


class MovieTower(nn.Module):
    """Turn movies into vectors, using the movie number and the genres.

    Args:
        genres: 1 where a movie has a genre, else 0, with shape (n_movies + 1, n_genres). Row i
            belongs to movie number i; row 0 is padding.
        size: The number of values in each vector.
    """

    def __init__(self, genres: torch.Tensor, size: int):
        super().__init__()
        self.register_buffer("genres", genres)
        self.movie_vector = torch.nn.Embedding(genres.shape[0], size, padding_idx=0)
        self.network = nn.Sequential(
            nn.Linear(genres.shape[1] + size, size),
            nn.ReLU(),
            nn.Linear(size, size),
        )

    def forward(self, movies: torch.Tensor) -> torch.Tensor:
        """Return one vector per movie.

        Args:
            movies: Movie numbers, with any shape, for example (users, length).

        Returns:
            Vectors, with the shape of movies plus one more dimension of the given size.
        """
        movies_embedding = self.movie_vector(movies)
        return self.network(torch.cat([movies_embedding, self.genres[movies]], dim=-1))


def average_of_movies(vectors: torch.Tensor, movies: torch.Tensor) -> torch.Tensor:
    """Return the average vector of the movies of each user, without the padding.

    Args:
        vectors: One vector per movie, with shape (users, length, size). The vectors of padding
            can have any values.
        movies: The numbers of these movies, with shape (users, length). 0 is padding.

    Returns:
        Vectors, with shape (users, size). Users without any movie get zeros.
    """
    mask = (movies != PADDING).unsqueeze(-1)
    total = (vectors * mask).sum(dim=1)
    count = mask.sum(dim=1).clamp(min=1)
    return total / count


class UserTower(nn.Module):
    """Turn the liked movies of a user into one vector. Their order does not matter.

    Args:
        size: The number of values in each vector.
    """

    def __init__(self, size: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(size, size),
            nn.ReLU(),
            nn.Linear(size, size),
        )

    def forward(self, vectors: torch.Tensor, movies: torch.Tensor) -> torch.Tensor:
        """Return one vector per user: their average movie, sent through a small network.

        Args:
            vectors: The vectors of the liked movies, with shape (users, length, size).
            movies: The numbers of these movies, with shape (users, length). 0 is padding.

        Returns:
            Vectors, with shape (users, size).
        """
        return self.network(average_of_movies(vectors, movies))


class TwoTowerModel(nn.Module):
    """Both towers together. The movie tower also describes the movies a user liked.

    Args:
        genres: The genres of every movie number, with shape (n_movies + 1, n_genres).
        size: The number of values in each vector.
    """

    def __init__(self, genres: torch.Tensor, size: int):
        super().__init__()
        self.movie_tower = MovieTower(genres, size)
        self.user_tower = UserTower(size)
