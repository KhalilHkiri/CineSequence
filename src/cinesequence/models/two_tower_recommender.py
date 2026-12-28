"""Recommend movies with the two-tower model. See docs/approach.md."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.tensorboard import SummaryWriter

from cinesequence.data.genres import load_genres
from cinesequence.data.hidden_movies import batches, hidden_chances, liked_movies
from cinesequence.data.sequences import PADDING
from cinesequence.models.two_tower import TwoTowerModel
from cinesequence.models.two_tower_training import hidden_movie_loss


class TwoTowerRecommender:
    """Recommend the movies whose place on the map fits the user best.

    Args:
        length: How many liked movies of each user the model sees in training.
        size: The number of values in each vector.
        n_epochs: How many times to ask every user one question.
        batch_size: How many users to put into one batch. Their hidden movies are the answers to
            choose from, so more users also make the questions harder.
        learning_rate: How far each step changes the model.
        seed: Makes the training start with the same random numbers every time.
        correct_popularity: Whether to make up for popular movies being a wrong answer so often.
    """

    def __init__(
        self,
        length: int = 50,
        size: int = 64,
        n_epochs: int = 20,
        batch_size: int = 1024,
        learning_rate: float = 0.001,
        seed: int = 0,
        correct_popularity: bool = True,
    ) -> None:
        self.length = length
        self.size = size
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.seed = seed
        self.correct_popularity = correct_popularity

    def fit(
        self,
        train: pd.DataFrame,
        movies: pd.DataFrame,
        log_dir: Path | None = None,
        after_epoch: Callable[[int], dict[str, float]] | None = None,
    ) -> "TwoTowerRecommender":
        """Train on the ratings.

        Args:
            train: One row per rating, with userId, movieId, rating and timestamp.
            movies: The table movies.csv, with movieId and genres.
            log_dir: Where to write the progress for TensorBoard. Nothing is written without it.
            after_epoch: Called with the number of each finished epoch. Returns numbers to log.
        """
        torch.manual_seed(self.seed)
        random = np.random.default_rng(self.seed)
        self._movie_ids = np.unique(train["movieId"].to_numpy())
        self._liked = liked_movies(train, self._movie_ids)
        numbers = np.searchsorted(self._movie_ids, train["movieId"].to_numpy()) + 1
        self._rated = pd.Series(numbers).groupby(train["userId"].to_numpy()).agg(np.array).to_dict()

        device = "cuda" if torch.cuda.is_available() else "cpu"
        genres = torch.from_numpy(load_genres(movies, self._movie_ids).table)
        self.model = TwoTowerModel(genres, self.size).to(device)
        liked = list(self._liked.values())
        chances = None
        if self.correct_popularity:
            chances = torch.from_numpy(hidden_chances(liked, len(self._movie_ids))).float()
            chances = chances.to(device)
        optimiser = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        log = SummaryWriter(log_dir) if log_dir is not None else None

        for number in range(1, self.n_epochs + 1):
            losses = []
            for batch in batches(liked, self.batch_size, self.length, random):
                seen, hidden = (torch.from_numpy(part).long().to(device) for part in batch)
                optimiser.zero_grad()
                loss = hidden_movie_loss(self.model, seen, hidden, chances)
                loss.backward()
                optimiser.step()
                losses.append(loss.detach())
            self._calculate_movie_vectors()
            results = after_epoch(number) if after_epoch is not None else {}
            if log is not None:
                average = torch.stack(losses).mean().item()
                for name, value in {"each epoch/loss": average, **results}.items():
                    log.add_scalar(name, value, number)
        if log is not None:
            log.close()
        return self

    @torch.no_grad()
    def _calculate_movie_vectors(self) -> None:
        """Save the place of every movie, because it is the same for all users."""
        device = next(self.model.parameters()).device
        every_movie = torch.arange(len(self._movie_ids) + 1, device=device)
        self._movie_vectors = self.model.movie_tower(every_movie)

    @torch.no_grad()
    def recommend(self, user_id: int, k: int) -> list[int]:
        """Return the k unrated movies with the highest scores, or none for unknown users."""
        rated = self._rated.get(user_id)
        if rated is None:
            return []
        device = self._movie_vectors.device
        liked = torch.from_numpy(self._liked[user_id]).long().to(device)[None]
        user = self.model.user_tower(self._movie_vectors[liked], liked)[0]
        scores = self._movie_vectors @ user
        scores[torch.from_numpy(rated).to(device)] = -torch.inf
        scores[PADDING] = -torch.inf
        best = scores.topk(min(k, len(self._movie_ids) - len(rated))).indices.cpu().numpy()
        return self._movie_ids[best - 1].tolist()
