"""Mint a short-lived Vertex AI access token for the passthrough suite.

The proxy's /vertex_ai passthrough forwards the caller's Authorization bearer to
Vertex whenever the proxy itself holds no credentials for the request's project +
region (see _prepare_vertex_auth_headers in llm_passthrough_endpoints.py). So the
test plays the role the vertexai SDK would: it mints a Google access token from
Application Default Credentials and sends it as the upstream bearer, while the
litellm virtual key travels separately in x-litellm-api-key for proxy auth and
spend attribution.

Kept out of the test body and the shared transport because token minting is a
credential concern, not an HTTP call against the proxy. google.auth is untyped, so
the token and project are validated to str here and a typed value is handed back.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol, cast

CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"


@dataclass(frozen=True, slots=True)
class VertexCredentials:
    access_token: str
    project: str


class _GoogleCredentials(Protocol):
    """The slice of a google.auth credential this module uses. google.auth ships no
    type stubs, so casting its untyped result to this Protocol keeps the boundary
    typed instead of leaking unknowns into the harness."""

    token: str | None

    def refresh(self, request: object) -> None: ...


def mint_vertex_credentials() -> VertexCredentials:
    """A fresh Vertex access token plus the project to bill, from ADC.

    Raises if ADC is absent or unusable (no `gcloud auth application-default
    login`, no service-account env); the suite's fixture turns that into a skip,
    since a missing credential is an environment gap, not a behavior failure.
    """
    import google.auth
    from google.auth.transport.requests import Request

    credentials, adc_project = cast(
        "tuple[_GoogleCredentials, str | None]",
        google.auth.default(scopes=[CLOUD_PLATFORM_SCOPE]),  # pyright: ignore[reportUnknownMemberType]
    )
    credentials.refresh(Request())

    token = credentials.token
    project = os.environ.get("VERTEXAI_PROJECT") or adc_project
    if not isinstance(token, str) or not token:
        raise RuntimeError("ADC refresh returned no access token")
    if not isinstance(project, str) or not project:
        raise RuntimeError("no Vertex project resolved; set VERTEXAI_PROJECT or an ADC quota project")
    return VertexCredentials(access_token=token, project=project)
