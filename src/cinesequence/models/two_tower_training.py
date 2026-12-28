"""Train the two-tower model. See docs/approach.md."""

import torch

from cinesequence.models.two_tower import TwoTowerModel


def in_batch_loss(
    users: torch.Tensor, hidden_movies: torch.Tensor, chances: torch.Tensor | None = None
) -> torch.Tensor:
    """Return how badly the users recognise their own hidden movie, averaged over all users.

    Every user has one hidden movie. The hidden movies of the other users are the wrong answers.

    Args:
        users: One vector per user, with shape (users, size).
        hidden_movies: The vector of the hidden movie of each user, with shape (users, size).
        chances: How likely each of these movies is to be hidden, with shape (users). With them,
            popular movies are no longer pushed down for being a wrong answer so often.

    Returns:
        The average cross-entropy, a single number.
    """
    scores = users @ hidden_movies.T
    if chances is not None:
        log_chances = torch.log(chances)
        scores = scores - log_chances
    answers = torch.arange(len(users)).long().to(users.device)
    return torch.nn.functional.cross_entropy(scores, answers)


def hidden_movie_loss(
    model: TwoTowerModel,
    seen: torch.Tensor,
    hidden: torch.Tensor,
    chances: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return how badly the model guesses the hidden movie of each user in the batch.

    Args:
        model: Both towers.
        seen: The numbers of the movies each user liked, with shape (users, length). 0 is padding.
        hidden: The number of the hidden movie of each user, with shape (users).
        chances: How likely every movie number is to be hidden, with shape (n_movies + 1). Optional.

    Returns:
        The average cross-entropy, a single number.
    """
    seen_vectors = model.movie_tower(seen)
    users = model.user_tower(seen_vectors, seen)
    movies = model.movie_tower(hidden)
    return in_batch_loss(users, movies, None if chances is None else chances[hidden])
