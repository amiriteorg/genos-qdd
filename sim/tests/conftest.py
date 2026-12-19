"""Shared fixtures for the Genos-Q sim tests. Run from the repo root:  python -m pytest sim/tests  (add -m "not slow" for the quick set)."""
import sys
from pathlib import Path

import pytest

SIM = Path(__file__).resolve().parents[1]
for p in (SIM, SIM / "train"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long-running (full validation gates, JAX env, PPO smoke)")


@pytest.fixture(scope="session")
def robot():
    import validate
    return validate.Robot()
