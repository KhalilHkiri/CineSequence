import numpy as np
import pytest

from personal_netflix.data.sequences import input_and_target


@pytest.mark.parametrize(
    ("history", "expected_input", "expected_target"),
    [
        ([12, 7, 31, 4, 19, 8], [12, 7, 31, 4, 19], [7, 31, 4, 19, 8]),  # Fits exactly
        ([12, 7, 31, 4], [0, 0, 12, 7, 31], [0, 0, 7, 31, 4]),  # Too short
        ([12, 7, 31, 4, 19], [0, 12, 7, 31, 4], [0, 7, 31, 4, 19]),  # Too short by one
        ([1, 2, 3, 4, 5, 6, 7, 8], [3, 4, 5, 6, 7], [4, 5, 6, 7, 8]),  # Too long
        ([12], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]),  # Nothing to guess
    ],
)
def test_input_and_target(history, expected_input, expected_target):
    inputs, targets = input_and_target(np.array(history), length=5)
    np.testing.assert_array_equal(inputs, expected_input)
    np.testing.assert_array_equal(targets, expected_target)


def test_input_and_target_are_arrays_of_the_same_type_as_the_history():
    history = np.array([12, 7, 31], dtype=np.int32)
    for result in input_and_target(history, length=5):
        assert isinstance(result, np.ndarray)
        assert result.dtype == history.dtype
