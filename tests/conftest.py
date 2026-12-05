import numpy as np
import pytest
from optics import Grid

from lithography import patterns as P
from lithography.imaging import Imager
from lithography.pupil import Optics
from lithography.resist import ResistModel
from lithography.source import SourceShape, sample


@pytest.fixture(scope="session")
def grid():
    return Grid.square(256, 5e-9)


@pytest.fixture(scope="session")
def optics_duv():
    return Optics()


@pytest.fixture(scope="session")
def src():
    return sample(SourceShape("disk", 0.5), 0.1)


@pytest.fixture(scope="session")
def imager(grid, optics_duv, src):
    return Imager(grid, optics_duv, src, kernel_tol=3e-2)


@pytest.fixture(scope="session")
def resist(imager, grid):
    """Resist anchored on the 100 nm trench array, as in the benchmarks."""
    from lithography.process_window import anchored

    a = P.anchor_trenches()
    return anchored(ResistModel(0.5), imager, a.target(grid), a.sites[0])


@pytest.fixture
def rng():
    return np.random.default_rng(1)
