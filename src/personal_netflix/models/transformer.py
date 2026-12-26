"""A transformer that guesses the next movie from the movies before it. See docs/approach.md."""

import math

import torch
from torch import nn

from personal_netflix.data.sequences import PADDING


class MovieAndPositionVectors(nn.Module):
    """Turn movie numbers into vectors that also say where in the history each movie is.

    Args:
        n_movies: The number of real movies. They are numbered from 1 to n_movies; 0 is padding.
        length: The number of positions in every history.
        size: The number of values in each vector.
    """

    def __init__(self, n_movies: int, length: int, size: int):
        super().__init__()
        self.movie_vectors = nn.Embedding(n_movies + 1, size, padding_idx=0)
        nn.init.normal_(self.movie_vectors.weight, mean=0, std=0.02)
        self.movie_vectors.weight.data[PADDING] = 0
        self.position_vectors = nn.Embedding(length, size)
        nn.init.normal_(self.position_vectors.weight, mean=0, std=0.02)
        self.length = length

    def forward(self, movies: torch.Tensor) -> torch.Tensor:
        """Return one vector per movie: its movie vector plus the vector of its position.

        Args:
            movies: Movie numbers, with shape (users, length).

        Returns:
            Vectors, with shape (users, length, size).
        """
        positions = self.position_vectors(torch.arange(self.length, device=movies.device))

        return self.movie_vectors(movies) + positions


def visible_positions(movies: torch.Tensor) -> torch.Tensor:
    """Return which positions each position may look at.

    A position may look at itself and at every real movie before it. It may never look at later
    movies, because that would show it the answer, or at padding before it.

    Args:
        movies: Movie numbers, with shape (users, length). 0 is padding.

    Returns:
        True or False, with shape (users, length, length). Entry [u, i, j] says whether, for
        user u, position i may look at position j.
    """
    not_later_than_me = torch.ones(
        (movies.size(1), movies.size(1)), dtype=torch.bool, device=movies.device
    )
    not_later_than_me = torch.tril(not_later_than_me)
    is_my_self = torch.eye(movies.size(1), dtype=torch.bool, device=movies.device)
    is_a_real_movie = torch.unsqueeze(movies != PADDING, dim=1)
    return (not_later_than_me & is_a_real_movie) | is_my_self


def attention(
    queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, visible: torch.Tensor
) -> torch.Tensor:
    """Return, for every position, a mix of the values of the positions it may look at.

    Args:
        queries: What each position looks for, with shape (users, length, size).
        keys: What each position offers, with shape (users, length, size).
        values: What each position passes on, with shape (users, length, value size).
        visible: Who may look at whom, from visible_positions, with shape (users, length, length).

    Returns:
        The mixes, with shape (users, length, value size).
    """
    softmax = nn.Softmax(dim=-1)
    fill_scores = ((queries @ (torch.transpose(keys, 1, 2))) / math.sqrt(keys.size(2))).masked_fill(
        ~visible, float("-inf")
    )
    return softmax(fill_scores) @ values


class SelfAttention(nn.Module):
    """Let every movie look back at the history, with queries, keys and values that are learned.

    Args:
        size: The number of values in each vector.
    """

    def __init__(self, size: int):
        super().__init__()
        self.to_query = nn.Linear(size, size)
        self.to_key = nn.Linear(size, size)
        self.to_value = nn.Linear(size, size)

    def forward(self, vectors: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
        """Return, for every position, a mix of the positions it may look at.

        Args:
            vectors: One vector per movie, with shape (users, length, size).
            visible: Who may look at whom, with shape (users, length, length).

        Returns:
            The mixes, with shape (users, length, size).
        """
        query = self.to_query(vectors)
        key = self.to_key(vectors)
        value = self.to_value(vectors)

        return attention(query, key, value, visible)


class Block(nn.Module):
    """Look at the other movies, then think about what was found.

    Args:
        size: The number of values in each vector.
    """

    def __init__(self, size: int):
        super().__init__()
        self.attention_norm = nn.LayerNorm(size)
        self.attention = SelfAttention(size)
        self.network_norm = nn.LayerNorm(size)
        self.network = nn.Sequential(nn.Linear(size, size), nn.ReLU(), nn.Linear(size, size))

    def forward(self, vectors: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
        """Return the vectors with the results of both steps added.

        Args:
            vectors: One vector per movie, with shape (users, length, size).
            visible: Who may look at whom, with shape (users, length, length).

        Returns:
            The new vectors, with shape (users, length, size).
        """
        norm_vectors = self.attention_norm(vectors)
        residual = self.attention(norm_vectors, visible) + vectors
        norm_residual = self.network_norm(residual)
        return self.network(norm_residual) + residual


class NextMovieTransformer(nn.Module):
    """Read each history in order and guess, at every position, which movie comes next.

    Args:
        n_movies: The number of real movies. They are numbered from 1 to n_movies; 0 is padding.
        length: The number of positions in every history.
        size: The number of values in each vector.
        n_blocks: How many blocks to run one after the other.
    """

    def __init__(self, n_movies: int, length: int, size: int, n_blocks: int):
        super().__init__()
        self.vectors = MovieAndPositionVectors(n_movies, length, size)
        self.blocks = nn.ModuleList([Block(size) for _ in range(n_blocks)])
        self.final_norm = nn.LayerNorm(size)

    def forward(self, movies: torch.Tensor) -> torch.Tensor:
        """Return, for every position, a vector that describes the history up to there.

        Args:
            movies: Movie numbers, with shape (users, length).

        Returns:
            Vectors, with shape (users, length, size).
        """
        vectors = self.vectors(movies)
        visible = visible_positions(movies)
        for block in self.blocks:
            vectors = block(vectors, visible)
        return self.final_norm(vectors)

    def scores(self, histories: torch.Tensor) -> torch.Tensor:
        """Return how well every movie fits as the next one.

        Args:
            histories: Vectors from forward, with shape (users, length, size) or (users, size).

        Returns:
            One score per movie, including padding, with shape (..., n_movies + 1).
        """
        return histories @ self.vectors.movie_vectors.weight.T
