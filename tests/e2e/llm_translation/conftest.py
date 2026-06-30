"""LLM-translation suite's `client` fixture.

The shared lifecycle (resources/scoped_key), proxy liveness skip, and e2e marker
live in the parent tests/e2e/conftest.py. PassthroughClient holds the shared
Gateway, so the `resources` fixture cleans up keys this suite creates.
"""

import pytest

from passthrough_client import PassthroughClient, build_client
from vertex_auth import VertexCredentials, mint_vertex_credentials


@pytest.fixture(scope="session")
def client() -> PassthroughClient:
    return build_client()


@pytest.fixture(scope="session")
def vertex_credentials() -> VertexCredentials:
    """Vertex credentials for the passthrough suite, or a skip when ADC is not
    configured. Missing credentials are an environment gap, not a behavior failure, so
    they skip like a missing provider key would.

    Safe to mint once per session even though a Google access token expires (~1h): the
    returned VertexCredentials holds the live ADC credential and re-mints the token on
    access (`access_token`) once it goes stale, so a test late in a slow run can't get
    a 401 from a token frozen at session start."""
    try:
        return mint_vertex_credentials()
    except ImportError as exc:
        # google-auth is not a core litellm dep; it ships transitively with the
        # extras the e2e/proxy environment installs (google-cloud-aiplatform in
        # litellm[extra_proxy]). Skip clearly if a bare environment lacks it.
        pytest.skip(f"google-auth not installed; install litellm[extra_proxy]: {exc}")
    except Exception as exc:  # noqa: BLE001 - any ADC failure is the same skip reason
        pytest.skip(
            "Vertex credentials unavailable; run `gcloud auth application-default "
            f"login` or set a service-account env: {exc}"
        )
