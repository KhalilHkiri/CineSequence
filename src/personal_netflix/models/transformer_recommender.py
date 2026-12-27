"""Recommend movies with the transformer. See docs/approach.md."""

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.tensorboard import SummaryWriter

from personal_netflix.data.sequences import (
    PADDING,
    fit_to_length,
    training_examples,
    user_histories,
)
from personal_netflix.models.transformer import NextMovieTransformer
from personal_netflix.models.transformer_training import train_one_epoch

LOG_EVERY = 50  # Steps. The loss of a single step jumps around, so we log averages.


# PyTorch keeps freed memory for later. Each step needs a slightly different amount, so without a
# limit it fills the whole graphics card, and training becomes several times slower.
MEMORY_LIMIT = 0.65


class TransformerRecommender:
    """Recommend the movies that the transformer expects next in a user's history.

    Args:
        length: How many of the latest movies the model sees.
        size: The number of values in each vector.
        n_blocks: How many blocks to run one after the other.
        n_epochs: How many times to train on all ratings.
        batch_size: How many pieces of history to use for each training step.
        learning_rate: How far each step changes the model.
        seed: Makes the training start with the same random numbers every time.
        use_stars: Whether the model sees how many stars each movie in the history got.
    """

    def __init__(
        self,
        length: int = 50,
        size: int = 64,
        n_blocks: int = 2,
        n_epochs: int = 5,
        batch_size: int = 64,
        learning_rate: float = 0.001,
        seed: int = 0,
        use_stars: bool = False,
    ) -> None:
        self.length = length
        self.size = size
        self.n_blocks = n_blocks
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.seed = seed
        self.use_stars = use_stars

    def fit(
        self,
        train: pd.DataFrame,
        log_dir: Path | None = None,
        after_epoch: Callable[[int], dict[str, float]] | None = None,
    ) -> "TransformerRecommender":
        """Train on the ratings.

        Args:
            train: One row per rating, with userId, movieId, rating and timestamp.
            log_dir: Where to write the progress for TensorBoard. Nothing is written without it.
            after_epoch: Called with the number of each finished epoch. Returns numbers to log.
        """
        torch.manual_seed(self.seed)
        examples = training_examples(train, self.length)
        self._movie_ids = examples.movie_ids
        self._histories = user_histories(train, self._movie_ids)
        inputs = torch.from_numpy(examples.inputs).long()
        targets = torch.from_numpy(examples.targets).long()
        stars = torch.from_numpy(examples.stars) if self.use_stars else None

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            torch.cuda.set_per_process_memory_fraction(MEMORY_LIMIT)
        self.model = NextMovieTransformer(
            len(self._movie_ids), self.length, self.size, self.n_blocks
        ).to(device)
        optimiser = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)

        log = SummaryWriter(log_dir) if log_dir is not None else None
        steps_per_epoch = math.ceil(len(inputs) / self.batch_size)
        recent: list[float] = []
        step = 0

        def after_step(loss: float) -> None:
            nonlocal step
            step += 1
            recent.append(loss)
            if log is not None and (step % LOG_EVERY == 0 or step % steps_per_epoch == 0):
                log.add_scalar("training/loss", sum(recent) / len(recent), step)
                log.add_scalar("training/epochs done (height)", step / steps_per_epoch, step)
                recent.clear()

        for number in range(1, self.n_epochs + 1):
            loss = train_one_epoch(
                self.model, optimiser, inputs, targets, self.batch_size, after_step, stars
            )
            results = after_epoch(number) if after_epoch is not None else {}
            if log is not None:
                for name, value in {"each epoch/loss": loss, **results}.items():
                    log.add_scalar(name, value, number)
        if log is not None:
            log.close()
        return self

    @torch.no_grad()
    def recommend(self, user_id: int, k: int) -> list[int]:
        """Return the k unseen movies with the highest scores, or none for unknown users."""
        history = self._histories.get(user_id)
        if history is None:
            return []
        device = next(self.model.parameters()).device
        movies, stars = (
            torch.from_numpy(fit_to_length(numbers, self.length))[None].to(device)
            for numbers in history
        )
        # The last position has seen the whole history, so only its scores matter.
        scores = self.model.scores(self.model(movies, stars if self.use_stars else None)[0, -1])
        scores[torch.from_numpy(history.movies).long().to(device)] = -torch.inf
        scores[PADDING] = -torch.inf
        n_unseen = len(self._movie_ids) - len(np.unique(history.movies))
        best = scores.topk(min(k, n_unseen)).indices.cpu().numpy()
        return self._movie_ids[best - 1].tolist()
