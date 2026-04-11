"""Shared pytest fixtures and configuration."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def seed_global_rng() -> None:
    """Ensure reproducibility across all tests."""
    np.random.seed(42)
