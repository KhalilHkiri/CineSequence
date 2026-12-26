import pytest
import torch

from personal_netflix.data.sequences import PADDING
from personal_netflix.models.transformer import MovieAndPositionVectors, visible_positions

N_MOVIES, LENGTH, SIZE = 10, 4, 3


@pytest.fixture
def vectors():
    torch.manual_seed(0)
    return MovieAndPositionVectors(N_MOVIES, LENGTH, SIZE)


def test_one_vector_per_movie(vectors):
    movies = torch.tensor([[0, 0, 7, 2], [5, 7, 1, N_MOVIES]])  # The last movie must work too
    assert vectors(movies).shape == (2, LENGTH, SIZE)


def test_adds_the_movie_vector_and_the_position_vector(vectors):
    result = vectors(torch.tensor([[5, 7, 1, 3]]))
    expected = vectors.movie_vectors.weight[7] + vectors.position_vectors.weight[1]
    torch.testing.assert_close(result[0, 1], expected)


def test_same_movie_at_another_position_gets_another_vector(vectors):
    result = vectors(torch.tensor([[7, 5, 1, 7]]))
    assert not torch.allclose(result[0, 0], result[0, 3])


def test_padding_has_a_zero_movie_vector_that_training_leaves_alone(vectors):
    assert torch.all(vectors.movie_vectors.weight[PADDING] == 0)
    vectors(torch.tensor([[0, 0, 7, 2]])).sum().backward()
    assert torch.all(vectors.movie_vectors.weight.grad[PADDING] == 0)
    assert torch.any(vectors.movie_vectors.weight.grad[7] != 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a graphics card")
def test_works_on_the_graphics_card(vectors):
    movies = torch.tensor([[0, 0, 7, 2]])
    on_card = vectors.cuda()(movies.cuda())
    assert on_card.device.type == "cuda"


@pytest.mark.parametrize(
    ("history", "expected"),
    [
        ([5, 7, 1, 3], [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]]),  # No padding
        ([0, 0, 7, 2], [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 1]]),  # Padding
        ([0, 0, 0, 0], [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),  # Only padding
    ],
)
def test_visible_positions(history, expected):
    visible = visible_positions(torch.tensor([history]))
    assert visible.dtype == torch.bool
    assert visible[0].int().tolist() == expected


def test_visible_positions_differ_between_users():
    visible = visible_positions(torch.tensor([[5, 7, 1, 3], [0, 0, 7, 2]]))
    assert visible.shape == (2, 4, 4)
    assert visible[0, 3].tolist() == [True, True, True, True]
    assert visible[1, 3].tolist() == [False, False, True, True]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a graphics card")
def test_visible_positions_works_on_the_graphics_card():
    assert visible_positions(torch.tensor([[0, 0, 7, 2]]).cuda()).device.type == "cuda"
