"""Small synthetic masks for unit tests ONLY. Never use these as evidence about real data."""
import numpy as np
import pytest


def square(mask: np.ndarray, top: int, left: int, size: int) -> np.ndarray:
    mask[top:top + size, left:left + size] = True
    return mask


@pytest.fixture
def empty() -> np.ndarray:
    return np.zeros((64, 64), dtype=bool)


@pytest.fixture
def full() -> np.ndarray:
    return np.ones((64, 64), dtype=bool)


@pytest.fixture
def single_building() -> np.ndarray:
    return square(np.zeros((64, 64), dtype=bool), 10, 10, 20)


@pytest.fixture
def separated_buildings() -> np.ndarray:
    m = np.zeros((64, 64), dtype=bool)
    for top, left in [(2, 2), (2, 40), (40, 2), (40, 40)]:
        square(m, top, left, 10)
    return m


@pytest.fixture
def touching_buildings() -> np.ndarray:
    """Two 10x10 'buildings' sharing a wall: in a semantic mask they merge into ONE region."""
    m = np.zeros((64, 64), dtype=bool)
    square(m, 10, 10, 10)
    square(m, 10, 20, 10)
    return m
