"""Shared fixtures. Tests must not depend on the CRAG_* values of the shell that runs them."""

import os

import pytest


@pytest.fixture(autouse=True)
def _clean_crag_env(monkeypatch):
    """Remove every CRAG_* variable; a test that needs one sets it itself."""
    for name in [n for n in os.environ if n.upper().startswith("CRAG_")]:
        monkeypatch.delenv(name, raising=False)
