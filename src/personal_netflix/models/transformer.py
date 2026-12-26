"""A transformer that guesses the next movie from the movies before it. See docs/approach.md."""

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
        self.position_vectors = nn.Embedding(length, size)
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
