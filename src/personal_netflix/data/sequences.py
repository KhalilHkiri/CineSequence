"""Turn rating histories into training examples for the transformer. See docs/approach.md."""

import numpy as np

PADDING = 0  # Means "nothing here", so real movies are numbered from 1.


def input_and_target(history: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Return what the model sees and what it must guess, both with exactly length numbers.

    At every position, the target is the movie that comes right after the input movie. Short
    histories are padded at the front. For long ones, only the latest movies are used.

    Args:
        history: The movie numbers of one user, oldest first.
        length: The number of positions.
    """
    return _fit(history[:-1], length), _fit(history[1:], length)


def _fit(movies: np.ndarray, length: int) -> np.ndarray:
    """Keep the latest movies and pad at the front, so the result has exactly length numbers."""
    latest = movies[-length:]
    fitted = np.full(length, PADDING, dtype=movies.dtype)
    fitted[length - len(latest) :] = latest
    return fitted
