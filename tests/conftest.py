from __future__ import annotations

from pathlib import Path

import pytest

from pantrybell.world import create_world


@pytest.fixture
def world(tmp_path: Path) -> Path:
    """A brand-new world in a temporary folder that pytest deletes afterwards."""
    return create_world(tmp_path / "world.db")
