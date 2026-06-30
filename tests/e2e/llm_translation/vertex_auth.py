"""Mint a Vertex AI access token for the passthrough suite and keep it fresh.

The proxy's /vertex_ai passthrough forwards the caller's Authorization bearer to
Vertex whenever the proxy itself holds no credentials for the request's project +
region (see _prepare_vertex_auth_headers in llm_passthrough_endpoints.py). So the
test plays the role the vertexai SDK would: it mints a Google access token from
Application Default Credentials and sends it as the upstream bearer, while the
litellm virtual key travels separately in x-litellm-api-key for proxy auth and
spend attribution.

A Google access token lives ~1h, so a token minted once and reused could go stale
and 401 upstream for a test that runs late in a slow session. To make that
impossible, VertexCredentials keeps the live ADC credential and re-mints the token
on access whenever it has expired, rather than caching a bare string.

Kept out of the test body and the shared transport because token minting is a
credential concern, not an HTTP call against the proxy. google.auth is untyped, so
its result is cast to a Protocol and the token/project are validated to str here. It
is imported lazily (like litellm core does in vertex_llm_base.py) because it is not a
core litellm dependency; it ships transitively with the extras the e2e/proxy
environment installs (google-cloud-aiplatform in litellm[extra_proxy]), and the
suite's fixture skips cleanly if a bare environment lacks it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol, cast

CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"


class _GoogleCredentials(Protocol):
    """The slice of a google.auth credential this module uses. google.auth ships no
    type stubs, so casting its untyped result to this Protocol keeps the boundary
    typed instead of leaking unknowns into the harness. `valid` is False once the
    token is missing or expired."""

    token: str | None
    valid: bool

    def refresh(self, request: object) -> None: ...


def _refresh(credentials: _GoogleCredentials) -> None:
    """Re-mint the access token from ADC (one token call to Google)."""
    from google.auth.transport.requests import Request

    credentials.refresh(Request())


@dataclass(frozen=True, slots=True)
class VertexCredentials:
    """ADC-backed Vertex credentials: the project to bill plus the live google.auth
    credential, so the access token is re-validated and re-minted at the point of use
    instead of handed to Vertex after it has expired."""

    project: str
    _credentials: _GoogleCredentials

    def is_valid(self) -> bool:
        """True while the held access token is present and unexpired."""
        return self._credentials.valid

    def invalidate(self) -> None:
        """Drop the cached token so the next `access_token` re-mints from ADC. Lets the
        e2e suite drive the refresh-on-expiry path for real without waiting ~1h for a
        token to actually expire; the next access performs a real Google token fetch."""
        self._credentials.token = None

    @property
    def access_token(self) -> str:
        """A currently-valid bearer token, re-fetched from ADC first if the cached one
        has expired. Read this at the moment of use so the token is never stale."""
        if not self.is_valid():
            _refresh(self._credentials)
        token = self._credentials.token
        if not isinstance(token, str) or not token:
            raise RuntimeError("ADC refresh returned no access token")
        return token


def mint_vertex_credentials() -> VertexCredentials:
    """ADC-backed Vertex credentials plus the project to bill.

    Raises if ADC is absent or unusable (no `gcloud auth application-default login`,
    no service-account env); the suite's fixture turns that into a skip, since a
    missing credential is an environment gap, not a behavior failure. The token then
    stays fresh on its own via VertexCredentials.access_token.
    """
    import google.auth

    credentials, adc_project = cast(
        "tuple[_GoogleCredentials, str | None]",
        google.auth.default(scopes=[CLOUD_PLATFORM_SCOPE]),  # pyright: ignore[reportUnknownMemberType]
    )
    _refresh(credentials)

    project = os.environ.get("VERTEXAI_PROJECT") or adc_project
    if not isinstance(credentials.token, str) or not credentials.token:
        raise RuntimeError("ADC refresh returned no access token")
    if not isinstance(project, str) or not project:
        raise RuntimeError("no Vertex project resolved; set VERTEXAI_PROJECT or an ADC quota project")
    return VertexCredentials(project=project, _credentials=credentials)
