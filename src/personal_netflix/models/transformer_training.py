"""Train the transformer on rating histories. See docs/approach.md."""

from collections.abc import Callable

import torch

from personal_netflix.data.sequences import PADDING
from personal_netflix.models.transformer import NextMovieTransformer


def next_movie_loss(
    model: NextMovieTransformer,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    stars: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return how badly the model guesses the next movies, averaged over all real targets.

    Positions whose target is padding do not count.

    Args:
        model: The transformer.
        inputs: The movies the model sees, with shape (users, length).
        targets: The movie that really came next at each position, with shape (users, length).
        stars: The star numbers of the inputs, with shape (users, length). Optional.

    Returns:
        The average cross-entropy, a single number.
    """
    real = model(inputs, stars)[inputs != PADDING]
    scores = model.scores(real)
    return torch.nn.functional.cross_entropy(scores, targets[inputs != PADDING])


def train_one_epoch(
    model: NextMovieTransformer,
    optimiser: torch.optim.Optimizer,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    batch_size: int = 64,
    after_step: Callable[[float], None] | None = None,
    stars: torch.Tensor | None = None,
) -> float:
    """Train on every piece once, in random order, and return the average loss of the steps.

    Args:
        model: The transformer. It is changed by the training.
        optimiser: Changes the weights of the model.
        inputs: The movies the model sees, with shape (pieces, length), in normal memory.
        targets: The movies it must guess, with shape (pieces, length), in normal memory.
        batch_size: How many pieces to use for each step. The last step may use fewer.
        after_step: Called with the loss of each step, for example to show the progress.
        stars: The star numbers of the inputs, with shape (pieces, length). Optional.
    """
    device = next(model.parameters()).device
    order = torch.randperm(len(inputs))
    losses = []
    for group in order.split(batch_size):
        optimiser.zero_grad()
        group_stars = stars[group].to(device) if stars is not None else None
        loss = next_movie_loss(
            model, inputs[group].to(device), targets[group].to(device), group_stars
        )
        loss.backward()
        optimiser.step()
        losses.append(loss.item())
        if after_step is not None:
            after_step(losses[-1])
    return sum(losses) / len(losses)
