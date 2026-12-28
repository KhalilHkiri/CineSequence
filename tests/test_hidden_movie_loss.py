from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cinesequence.data.hidden_movies import batches
from cinesequence.models.two_tower import TwoTowerModel
from cinesequence.models.two_tower_training import hidden_movie_loss

# The movies 1 to 4 are cartoons, the movies 5 to 8 are horror movies. Row 0 is padding.
GENRES = torch.tensor([[0.0, 0.0]] + [[1.0, 0.0]] * 4 + [[0.0, 1.0]] * 4)
SEEN = torch.tensor([[0, 1, 2], [5, 6, 7]])  # A cartoon fan and a horror fan
HIDDEN = torch.tensor([3, 8])


@pytest.fixture
def model():
    torch.manual_seed(0)
    return TwoTowerModel(GENRES, size=8)


def test_returns_a_single_positive_number(model):
    loss = hidden_movie_loss(model, SEEN, HIDDEN)
    assert loss.shape == ()
    assert loss > 0


def test_the_order_of_the_seen_movies_and_more_padding_do_not_matter(model):
    other = torch.tensor([[2, 0, 0, 0, 1], [7, 0, 5, 6, 0]])
    torch.testing.assert_close(
        hidden_movie_loss(model, SEEN, HIDDEN), hidden_movie_loss(model, other, HIDDEN)
    )


def test_seen_and_hidden_movies_both_matter(model):
    loss = hidden_movie_loss(model, SEEN, HIDDEN)
    assert not torch.isclose(loss, hidden_movie_loss(model, SEEN, HIDDEN.flip(0)))
    assert not torch.isclose(loss, hidden_movie_loss(model, SEEN.flip(0), HIDDEN))


def test_every_weight_learns(model):
    hidden_movie_loss(model, SEEN, HIDDEN).backward()
    assert all(p.grad is not None and p.grad.any() for p in model.parameters())


def test_training_teaches_which_movies_fit_together(model):
    optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
    fans, random = [np.array([1, 2, 3, 4]), np.array([5, 6, 7, 8])], np.random.default_rng(0)
    for _ in range(200):
        seen, hidden = next(batches(fans, batch_size=2, length=3, random=random))
        optimiser.zero_grad()
        hidden_movie_loss(model, torch.from_numpy(seen), torch.from_numpy(hidden)).backward()
        optimiser.step()
    assert hidden_movie_loss(model, SEEN, HIDDEN) < 0.1  # Guessing would be 0.69


def test_every_user_chooses_between_the_movies_and_not_the_other_way_round():
    # Stand-ins for the towers with fixed places on the map: Anna, Ben and Cleo from the other test.
    places = torch.cat([torch.zeros(1, 3), torch.eye(3)])
    users = torch.tensor([[2.0, 0.0, -1.0], [0.5, 1.0, 0.0], [-1.0, 0.0, 3.0]])
    model = SimpleNamespace(
        movie_tower=lambda movies: places[movies], user_tower=lambda vectors, movies: users
    )
    loss = hidden_movie_loss(model, torch.tensor([[2, 3], [1, 3], [1, 2]]), torch.tensor([1, 2, 3]))
    assert loss.item() == pytest.approx(0.3053, abs=1e-4)
