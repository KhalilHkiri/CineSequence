import itertools

import pytest

from cinesequence import store


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    """Every moment is different. The clock of Windows can stand still for 15 milliseconds."""
    moments = itertools.count(1_700_000_000_000_000)
    monkeypatch.setattr(store, "now", lambda: next(moments))
