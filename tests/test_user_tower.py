import torch

from cinesequence.models.two_tower import UserTower, average_of_movies

SHREK, TOY_STORY, PADDED = [0.9, 0.1], [0.7, 0.3], [5.0, 5.0]


def user_tower(size):
    torch.manual_seed(0)
    return UserTower(size)


def test_average_ignores_padding():
    vectors = torch.tensor([[PADDED, SHREK, TOY_STORY]])
    average = average_of_movies(vectors, torch.tensor([[0, 1, 2]]))
    torch.testing.assert_close(average, torch.tensor([[0.8, 0.2]]))


def test_every_user_has_their_own_number_of_movies():
    vectors = torch.tensor([[PADDED, SHREK, TOY_STORY], [PADDED, PADDED, TOY_STORY]])
    average = average_of_movies(vectors, torch.tensor([[0, 1, 2], [0, 0, 2]]))
    torch.testing.assert_close(average, torch.tensor([[0.8, 0.2], TOY_STORY]))


def test_users_without_movies_get_zeros():
    average = average_of_movies(torch.tensor([[PADDED, PADDED]]), torch.tensor([[0, 0]]))
    assert average.tolist() == [[0, 0]]


def test_average_does_not_change_the_vectors():
    vectors = torch.tensor([[PADDED, SHREK]])
    average_of_movies(vectors, torch.tensor([[0, 1]]))
    torch.testing.assert_close(vectors, torch.tensor([[PADDED, SHREK]]))


def test_one_vector_per_user():
    vectors, movies = torch.randn(4, 3, 8), torch.randint(1, 10, (4, 3))
    assert user_tower(8)(vectors, movies).shape == (4, 8)


def test_the_order_of_the_movies_does_not_matter():
    vectors, movies = torch.randn(4, 3, 8), torch.tensor([[0, 1, 2]] * 4)
    order = [2, 0, 1]
    model = user_tower(8)
    torch.testing.assert_close(model(vectors, movies), model(vectors[:, order], movies[:, order]))


def test_the_user_tower_is_a_network_with_a_bend():
    # A purely linear network would send the middle of two users to the middle of their vectors.
    a, b = torch.randn(1, 1, 8), torch.randn(1, 1, 8)
    model, movies = user_tower(8), torch.tensor([[1]])
    middle = (model(a, movies) + model(b, movies)) / 2
    assert not torch.allclose(model((a + b) / 2, movies), middle, atol=1e-5)


def test_vectors_can_have_positive_and_negative_values():
    vectors = user_tower(8)(torch.randn(4, 3, 8), torch.ones(4, 3, dtype=torch.long))
    assert vectors.min() < 0 < vectors.max()


def test_training_changes_every_weight():
    model = user_tower(8)
    model(torch.randn(16, 3, 8), torch.ones(16, 3, dtype=torch.long)).square().sum().backward()
    assert all(p.grad is not None and p.grad.any() for p in model.parameters())
