import copy
import math

import pytest
import torch

from cinesequence.models import transformer_training
from cinesequence.models.transformer import NextMovieTransformer
from cinesequence.models.transformer_training import next_movie_loss, train_one_epoch


@pytest.fixture
def model():
    torch.manual_seed(0)
    return NextMovieTransformer(n_movies=10, length=4, size=8, n_blocks=2)


def test_loss_is_the_average_over_the_real_targets(model):
    inputs = torch.tensor([[0, 0, 7, 2], [5, 7, 1, 3]])
    targets = torch.tensor([[0, 0, 2, 9], [7, 1, 3, 4]])
    percentages = model.scores(model(inputs)).softmax(dim=-1)
    losses = [
        -percentages[user, position, targets[user, position]].log()
        for user, position in [(0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3)]
    ]
    torch.testing.assert_close(next_movie_loss(model, inputs, targets), sum(losses) / 6)


def test_training_with_the_loss_teaches_a_simple_pattern(model):
    inputs = torch.tensor([[1, 2, 3, 4], [0, 0, 5, 6]])
    targets = torch.tensor([[2, 3, 4, 5], [0, 0, 6, 7]])
    optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(100):
        optimiser.zero_grad()
        next_movie_loss(model, inputs, targets).backward()
        optimiser.step()
    guesses = model.scores(model(inputs)).argmax(dim=-1)
    assert guesses[0].tolist() == [2, 3, 4, 5]
    assert guesses[1, 2:].tolist() == [6, 7]


def test_untrained_model_is_about_as_good_as_blind_guessing():
    torch.manual_seed(0)
    model = NextMovieTransformer(n_movies=2000, length=20, size=64, n_blocks=2)
    movies = torch.randint(1, 2001, (16, 21))
    loss = next_movie_loss(model, movies[:, :-1], movies[:, 1:]).item()
    assert loss == pytest.approx(math.log(2000), abs=0.2)


@pytest.fixture
def pieces():
    """Ten different pieces in which the next movie is always one higher."""
    movies = torch.arange(1, 6).repeat(10, 1) + torch.arange(10)[:, None] % 6
    return movies[:, :-1], movies[:, 1:]


def test_one_epoch_uses_every_piece_once_in_a_new_order(model, monkeypatch):
    inputs = torch.arange(10)[:, None].repeat(1, 4)  # Piece i contains only the number i
    seen = []

    def remember(model, batch, targets, stars=None):
        assert torch.equal(batch, targets)  # Inputs and targets must stay together
        seen.append(batch[:, 0].tolist())
        return next_movie_loss(model, batch, targets)

    monkeypatch.setattr(transformer_training, "next_movie_loss", remember)
    optimiser = torch.optim.SGD(model.parameters(), lr=0.0)
    train_one_epoch(model, optimiser, inputs, inputs.clone(), batch_size=4)
    train_one_epoch(model, optimiser, inputs, inputs.clone(), batch_size=4)

    assert [len(batch) for batch in seen] == [4, 4, 2, 4, 4, 2]
    first, second = sum(seen[:3], []), sum(seen[3:], [])
    assert sorted(first) == sorted(second) == list(range(10))
    assert first != second


def test_training_lowers_the_loss(model, pieces):
    optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = [train_one_epoch(model, optimiser, *pieces, batch_size=4) for _ in range(30)]
    assert isinstance(losses[0], float)
    assert losses[-1] < losses[0] / 5


def test_old_gradients_are_cleared(model, pieces):
    other = copy.deepcopy(model)
    for weight in other.parameters():
        weight.grad = torch.full_like(weight, 100.0)
    for each in (model, other):
        train_one_epoch(each, torch.optim.SGD(each.parameters(), lr=0.1), *pieces, batch_size=10)
    for weight, same in zip(model.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(weight, same)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a graphics card")
def test_training_works_on_the_graphics_card(model, pieces):
    model = model.cuda()
    train_one_epoch(model, torch.optim.Adam(model.parameters()), *pieces, batch_size=4)


def test_loss_uses_the_stars(model):
    inputs, targets = torch.tensor([[0, 3, 4, 5]]), torch.tensor([[0, 4, 5, 6]])
    stars = torch.tensor([[0, 10, 1, 6]])
    real = torch.tensor([1, 2, 3])
    scores = model.scores(model(inputs, stars)[0, real])
    expected = torch.nn.functional.cross_entropy(scores, targets[0, real])
    torch.testing.assert_close(next_movie_loss(model, inputs, targets, stars=stars), expected)
    without_stars = next_movie_loss(model, inputs, targets)
    assert not torch.allclose(without_stars, expected)


def test_every_piece_is_trained_with_its_own_stars(model, monkeypatch):
    # The stars repeat the movie numbers, so a mix-up would show.
    inputs = torch.arange(1, 9).reshape(8, 1).repeat(1, model.vectors.length)
    seen = []

    def watch(movies, stars=None):
        seen.append((movies.clone(), stars.clone()))
        return original(movies, stars)

    original = model.forward
    monkeypatch.setattr(model, "forward", watch)
    optimiser = torch.optim.SGD(model.parameters(), lr=0)
    train_one_epoch(model, optimiser, inputs, inputs.clone(), batch_size=3, stars=inputs.clone())
    assert len(seen) == 3
    for movies, stars in seen:
        torch.testing.assert_close(movies, stars)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a graphics card")
def test_training_with_stars_works_on_the_graphics_card(model, pieces):
    model.cuda()
    stars = (pieces[0] != 0).long() * 10
    train_one_epoch(model, torch.optim.Adam(model.parameters()), *pieces, batch_size=4, stars=stars)


def test_hidden_targets_do_not_count(model):
    inputs = torch.tensor([[0, 1, 2, 3]])
    targets = torch.tensor([[0, 0, 3, 0]])  # Only position 2 has something to guess
    percentages = model.scores(model(inputs)).softmax(dim=-1)
    expected = -percentages[0, 2, 3].log()
    torch.testing.assert_close(next_movie_loss(model, inputs, targets), expected)
