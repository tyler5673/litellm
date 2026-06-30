"""LLM-translation suite's `client` fixture.

The shared lifecycle (resources/scoped_key), proxy liveness skip, and e2e marker
live in the parent tests/e2e/conftest.py. PassthroughClient holds the shared
Gateway, so the `resources` fixture cleans up keys this suite creates. The Vertex
credential fixtures live alongside the Vertex tests in test_vertex_passthrough_e2e.py.
"""

import pytest

from passthrough_client import PassthroughClient, build_client


@pytest.fixture(scope="session")
def client() -> PassthroughClient:
    return build_client()
