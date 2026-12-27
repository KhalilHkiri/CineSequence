import pytest
import torch

from personal_netflix.data.sequences import PADDING
from personal_netflix.models.transformer import (
    Block,
    MovieAndPositionVectors,
    NextMovieTransformer,
    SelfAttention,
    attention,
    visible_positions,
)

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


# Star numbers count half stars: 0.5 stars is 1, 3 stars is 6 and 5 stars is 10. 0 is padding.
def test_adds_the_star_vector_too(vectors):
    result = vectors(torch.tensor([[5, 7, 1, 3]]), torch.tensor([[2, 10, 1, 6]]))
    expected = (
        vectors.movie_vectors.weight[7]
        + vectors.position_vectors.weight[1]
        + vectors.star_vectors.weight[10]
    )
    torch.testing.assert_close(result[0, 1], expected)


def test_loved_and_hated_movies_get_different_vectors(vectors):
    movies = torch.tensor([[5, 7, 1, 3]])
    loved = vectors(movies, torch.tensor([[6, 10, 6, 6]]))
    hated = vectors(movies, torch.tensor([[6, 1, 6, 6]]))
    assert not torch.allclose(loved[0, 1], hated[0, 1])
    torch.testing.assert_close(loved[0, 2], hated[0, 2])  # The other movies stay the same


def test_works_without_stars_like_before(vectors):
    result = vectors(torch.tensor([[5, 7, 1, 3]]))
    expected = vectors.movie_vectors.weight[7] + vectors.position_vectors.weight[1]
    torch.testing.assert_close(result[0, 1], expected)


def test_padding_has_a_zero_star_vector_that_training_leaves_alone(vectors):
    assert torch.all(vectors.star_vectors.weight[PADDING] == 0)
    vectors(torch.tensor([[0, 0, 7, 2]]), torch.tensor([[0, 0, 10, 3]])).sum().backward()
    assert torch.all(vectors.star_vectors.weight.grad[PADDING] == 0)
    assert torch.any(vectors.star_vectors.weight.grad[10] != 0)


def test_star_vectors_start_with_small_numbers(vectors):
    assert vectors.star_vectors.weight.abs().max() < 0.2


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


def test_attention_gives_the_worked_example():
    queries = torch.tensor([[[1.0, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]]])
    keys = torch.tensor([[[1.0, 1, 1, 1], [0, 0, 0, 0], [1, 1, 0, 0]]])
    values = torch.tensor([[[1.0, 0], [0, 1], [1, 1]]])
    result = attention(queries, keys, values, visible_positions(torch.tensor([[5, 7, 1]])))
    expected = torch.tensor([[[1.000, 0.000], [0.881, 0.119], [0.910, 0.335]]])
    torch.testing.assert_close(result, expected, atol=0.001, rtol=0)


def test_attention_matches_pytorch():
    torch.manual_seed(0)
    queries, keys, values = torch.randn(3, 2, 4, 8)
    visible = visible_positions(torch.tensor([[0, 0, 7, 2], [5, 7, 1, 3]]))
    expected = torch.nn.functional.scaled_dot_product_attention(queries, keys, values, visible)
    torch.testing.assert_close(attention(queries, keys, values, visible), expected)


def test_attention_ignores_later_movies():
    torch.manual_seed(0)
    queries, keys, values = torch.randn(3, 1, 4, 8)
    visible = visible_positions(torch.tensor([[5, 7, 1, 3]]))
    before = attention(queries, keys, values, visible)
    keys[0, 3], values[0, 3] = 100, 100  # Change only the last movie
    after = attention(queries, keys, values, visible)
    torch.testing.assert_close(after[0, :3], before[0, :3])
    assert not torch.allclose(after[0, 3], before[0, 3])


@pytest.fixture
def self_attention():
    torch.manual_seed(0)
    return SelfAttention(size=8)


def test_self_attention_uses_its_own_queries_keys_and_values(self_attention):
    vectors = torch.randn(2, 4, 8)
    visible = visible_positions(torch.tensor([[0, 0, 7, 2], [5, 7, 1, 3]]))
    result = self_attention(vectors, visible)
    expected = attention(
        self_attention.to_query(vectors),
        self_attention.to_key(vectors),
        self_attention.to_value(vectors),
        visible,
    )
    assert result.shape == (2, 4, 8)
    torch.testing.assert_close(result, expected)


def test_queries_keys_and_values_are_three_different_versions(self_attention):
    vectors = torch.randn(2, 4, 8)
    queries, keys, values = (
        layer(vectors)
        for layer in (self_attention.to_query, self_attention.to_key, self_attention.to_value)
    )
    assert not torch.allclose(queries, keys)
    assert not torch.allclose(keys, values)
    assert not torch.allclose(queries, values)


def test_training_can_change_all_three_matrices(self_attention):
    visible = visible_positions(torch.tensor([[5, 7, 1, 3]]))
    self_attention(torch.randn(1, 4, 8), visible).sum().backward()
    for layer in (self_attention.to_query, self_attention.to_key, self_attention.to_value):
        assert torch.any(layer.weight.grad != 0)


@pytest.fixture
def block():
    torch.manual_seed(0)
    return Block(size=8)


def test_block_adds_both_steps_to_the_vectors(block):
    vectors = torch.randn(2, 4, 8)
    visible = visible_positions(torch.tensor([[0, 0, 7, 2], [5, 7, 1, 3]]))
    looked = vectors + block.attention(block.attention_norm(vectors), visible)
    expected = looked + block.network(block.network_norm(looked))
    torch.testing.assert_close(block(vectors, visible), expected)


def test_block_network_is_not_just_one_matrix(block):
    a, b = torch.randn(2, 8)
    nothing = block.network(torch.zeros(8))
    # Without something like ReLU in between, these two would be equal.
    together = block.network(a + b) - nothing
    apart = (block.network(a) - nothing) + (block.network(b) - nothing)
    assert not torch.allclose(together, apart, atol=1e-4)


def test_block_does_not_look_at_later_movies(block):
    vectors = torch.randn(1, 4, 8)
    visible = visible_positions(torch.tensor([[5, 7, 1, 3]]))
    before = block(vectors, visible)
    vectors[0, 3] = torch.randn(8)  # Change only the last movie
    torch.testing.assert_close(block(vectors, visible)[0, :3], before[0, :3])


@pytest.fixture
def model():
    torch.manual_seed(0)
    return NextMovieTransformer(N_MOVIES, LENGTH, size=8, n_blocks=2)


def test_model_runs_all_parts_in_order(model):
    movies = torch.tensor([[0, 0, 7, 2], [5, 7, 1, N_MOVIES]])
    expected = model.vectors(movies)
    assert len(model.blocks) == 2
    for block in model.blocks:
        expected = block(expected, visible_positions(movies))
    expected = model.final_norm(expected)
    assert model(movies).shape == (2, LENGTH, 8)
    torch.testing.assert_close(model(movies), expected)


def test_scores_compare_the_history_with_every_movie(model):
    histories = model(torch.tensor([[0, 0, 7, 2], [5, 7, 1, 3]]))
    scores = model.scores(histories)
    assert scores.shape == (2, LENGTH, N_MOVIES + 1)
    expected = torch.dot(histories[1, 3], model.vectors.movie_vectors.weight[6])
    torch.testing.assert_close(scores[1, 3, 6], expected)
    # To recommend, we only need the last position of each user.
    torch.testing.assert_close(model.scores(histories[:, -1]), scores[:, -1])


def test_model_does_not_see_the_answer(model):
    one = model(torch.tensor([[5, 7, 1, 3]]))
    other = model(torch.tensor([[5, 7, 1, 8]]))  # Only the last movie differs
    torch.testing.assert_close(one[0, :3], other[0, :3])
    assert not torch.allclose(one[0, 3], other[0, 3])


def test_model_uses_the_stars_but_never_later_ones(model):
    movies = torch.tensor([[5, 7, 1, 3]])
    loved = model(movies, torch.tensor([[6, 6, 10, 6]]))
    hated = model(movies, torch.tensor([[6, 6, 1, 6]]))  # Only the third movie's stars differ
    torch.testing.assert_close(loved[0, :2], hated[0, :2])
    assert not torch.allclose(loved[0, 2], hated[0, 2])
    assert not torch.allclose(loved[0, 3], hated[0, 3])


def test_model_training_reaches_every_part(model):
    result = model(torch.tensor([[5, 7, 1, 3]]), torch.tensor([[6, 10, 1, 6]]))
    model.scores(result).logsumexp(dim=-1).sum().backward()
    without_gradient = [name for name, weight in model.named_parameters() if weight.grad is None]
    assert len(list(model.parameters())) > 20  # The blocks must be registered with PyTorch
    assert without_gradient == []
