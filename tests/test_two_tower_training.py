import math

import pytest
import torch

from cinesequence.models.two_tower_training import in_batch_loss

# With these movie vectors, the score of a movie is simply one of the numbers of the user.
SHREK, ALIEN, TITANIC = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]
MOVIES = torch.tensor([SHREK, ALIEN, TITANIC])
ANNA, BEN, CLEO = [2.0, 0.0, -1.0], [0.5, 1.0, 0.0], [-1.0, 0.0, 3.0]
USERS = torch.tensor([ANNA, BEN, CLEO])


def test_loss_is_the_average_over_the_users():
    # The percentage that each user gives to their own hidden movie, calculated by hand
    anna = math.exp(2) / (math.exp(2) + math.exp(0) + math.exp(-1))
    ben = math.exp(1) / (math.exp(0.5) + math.exp(1) + math.exp(0))
    cleo = math.exp(3) / (math.exp(-1) + math.exp(0) + math.exp(3))
    expected = -(math.log(anna) + math.log(ben) + math.log(cleo)) / 3
    assert in_batch_loss(USERS, MOVIES).item() == pytest.approx(expected)


def test_equal_scores_are_blind_guessing():
    assert in_batch_loss(torch.zeros(4, 8), torch.randn(4, 8)).item() == pytest.approx(math.log(4))


def test_the_wrong_movies_give_a_higher_loss():
    right = in_batch_loss(USERS, MOVIES)
    wrong = in_batch_loss(USERS, MOVIES[[1, 2, 0]])
    assert right < wrong


def test_training_brings_users_to_their_movie_and_away_from_the_others():
    torch.manual_seed(0)
    users, movies = (torch.randn(5, 8, requires_grad=True) for _ in range(2))
    optimiser = torch.optim.Adam([users, movies], lr=0.05)
    for _ in range(200):
        optimiser.zero_grad()
        in_batch_loss(users, movies).backward()
        optimiser.step()
    for number, user in enumerate(users):
        scores = [torch.dot(user, movie).item() for movie in movies]
        assert scores.index(max(scores)) == number


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a graphics card")
def test_works_on_the_graphics_card():
    loss = in_batch_loss(USERS.cuda(), MOVIES.cuda())
    torch.testing.assert_close(loss.cpu(), in_batch_loss(USERS, MOVIES))


def test_chances_lower_the_scores_of_popular_movies():
    # Shrek is hidden twice as often as the others. e^(score - log(chance)) = e^score / chance
    chances = torch.tensor([0.02, 0.01, 0.01])
    anna = math.exp(2) / 2 / (math.exp(2) / 2 + math.exp(0) + math.exp(-1))
    ben = math.exp(1) / (math.exp(0.5) / 2 + math.exp(1) + math.exp(0))
    cleo = math.exp(3) / (math.exp(-1) / 2 + math.exp(0) + math.exp(3))
    expected = -(math.log(anna) + math.log(ben) + math.log(cleo)) / 3
    assert in_batch_loss(USERS, MOVIES, chances).item() == pytest.approx(expected)


def test_equal_chances_change_nothing():
    with_chances = in_batch_loss(USERS, MOVIES, torch.full((3,), 0.01))
    torch.testing.assert_close(with_chances, in_batch_loss(USERS, MOVIES))


def test_popular_movies_end_up_with_a_higher_score():
    # Nobody has any taste here: the right answer is movie 0 in 9 of 10 cases, and movie 1 in 1.
    movies = torch.nn.Parameter(torch.zeros(2, 1))
    users, hidden = torch.ones(10, 1), torch.tensor([0] * 9 + [1])
    chances = torch.tensor([0.9, 0.1])[hidden]
    optimiser = torch.optim.Adam([movies], lr=0.05)
    for _ in range(300):
        optimiser.zero_grad()
        in_batch_loss(users, movies[hidden], chances).backward()
        optimiser.step()
    popular, rare = movies.flatten().tolist()
    assert popular - rare == pytest.approx(math.log(9), abs=0.05)
