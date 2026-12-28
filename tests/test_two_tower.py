import pytest
import torch

from cinesequence.models.two_tower import MovieTower

SIZE = 8
# The columns are animation, comedy and horror. Row 0 is padding.
GENRES = torch.tensor([[0, 0, 0], [1, 1, 0], [1, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=torch.float32)


def tower(genres=GENRES):
    torch.manual_seed(0)
    return MovieTower(genres, SIZE)


def test_one_vector_per_movie():
    assert tower()(torch.tensor([1, 4])).shape == (2, SIZE)
    assert tower()(torch.tensor([[1, 2, 3], [4, 3, 2]])).shape == (2, 3, SIZE)


def test_movies_with_the_same_genres_get_different_vectors():
    shrek, toy_story = tower()(torch.tensor([1, 2]))
    assert not torch.allclose(shrek, toy_story)


def test_genres_change_the_vector_of_their_movie_only():
    changed = GENRES.clone()
    changed[1] = torch.tensor([0, 0, 1])  # Movie 1 is a horror movie now
    movies = torch.tensor([1, 2])
    before, after = tower()(movies), tower(changed)(movies)
    assert not torch.allclose(before[0], after[0])
    torch.testing.assert_close(before[1], after[1])


def test_a_genre_can_mean_something_else_together_with_another_one():
    # If the model only added up its inputs, comedy would always have the same effect, with or
    # without horror. Movies 1 to 4: nothing, comedy, horror, comedy and horror.
    model = tower(torch.tensor([[0.0, 0], [0, 0], [1, 0], [0, 1], [1, 1]]))
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.shape[0] == 5:  # The vectors of the movie numbers
                parameter.zero_()
    nothing, comedy, horror, both = model(torch.tensor([1, 2, 3, 4]))
    assert not torch.allclose(comedy - nothing, both - horror, atol=1e-5)


def test_vectors_can_have_positive_and_negative_values():
    vectors = tower()(torch.tensor([1, 2, 3, 4]))
    assert vectors.min() < 0 < vectors.max()


def test_training_changes_every_weight_but_not_the_genres():
    model = tower()
    model(torch.tensor([1, 2, 3, 4])).square().sum().backward()
    assert all(p.grad is not None and p.grad.any() for p in model.parameters())
    assert not any(p.shape == GENRES.shape and torch.equal(p, GENRES) for p in model.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a graphics card")
def test_genres_move_to_the_graphics_card_with_the_model():
    assert tower().cuda()(torch.tensor([1, 2]).cuda()).shape == (2, SIZE)
