"""Live e2e for Vertex AI through the proxy: native passthrough spend tracking, ADC
token freshness, and adding a vertex deployment through the model-management API.

Passthrough ports the de-flake of the SDK-based spend test (#31689). That test
configured the vertexai SDK with an api_endpoint override pointing at the proxy, but
the SDK intermittently ignored the override and billed the public Vertex endpoint
directly, so the request never reached LiteLLM and no spend was recorded; the bypass,
not logging lag, was the flake. Driving raw HTTP through the shared transport always
reaches the proxy, which the harness already guarantees, so the only residual
nondeterminism is the ~60s async spend flush the poll absorbs.

Auth mirrors the vertexai SDK's split: the litellm virtual key travels in
x-litellm-api-key for proxy auth and spend attribution, and a Google access token
minted from ADC travels in Authorization. Because the proxy holds no credentials for
this project + region (VERTEX_LOCATION is deliberately not configured in the gateway
model_list), it forwards that token straight to Vertex. The credential helper lives
in this file (no separate module) so everything Vertex reads as one spec.

A Google access token expires (~1h), so VertexCredentials holds the live ADC
credential and re-mints the token on access once it goes stale rather than caching a
bare string; the freshness test proves that against real Google + Vertex. The
model-management test adds a vertex_ai deployment via /model/new with the same ADC
and proves it is usable and costed before tearing it down.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import pytest
from pydantic import BaseModel

from e2e_config import unique_marker
from e2e_http import NoBody, require_successful_call, unwrap
from lifecycle import ResourceManager
from models import ChatBody, ChatMessage, SpendLogRow
from passthrough_client import PassthroughClient

pytestmark = pytest.mark.e2e

VERTEX_MODEL = "gemini-2.5-flash"

# A region the gateway model_list configures no vertex deployment for, so the proxy
# has no credentials of its own for it and forwards the caller's Authorization bearer
# to Vertex (the passthrough path #31689 exercises). Picking a configured region
# instead would make the proxy mint its own token and ignore the one under test.
VERTEX_LOCATION = os.environ.get("VERTEXAI_LOCATION", "us-east5")

CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"


# ---- ADC credentials ----------------------------------------------------------
# google.auth ships no type stubs (it is not a core litellm dep; it comes in with the
# extras the e2e/proxy environment installs, google-cloud-aiplatform in
# litellm[extra_proxy]) and is imported lazily the way litellm core does in
# vertex_llm_base.py, so the fixtures skip cleanly if a bare environment lacks it.


class _GoogleCredentials(Protocol):
    """The slice of a google.auth credential used here. Cast to keep the untyped
    boundary from leaking unknowns into the harness. `valid` is False once the token
    is missing or expired."""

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
        freshness test drive the refresh-on-expiry path for real without waiting ~1h
        for a token to actually expire; the next access performs a real Google fetch."""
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
    no service-account env); the fixture turns that into a skip, since a missing
    credential is an environment gap, not a behavior failure.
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


@pytest.fixture(scope="session")
def vertex_credentials() -> VertexCredentials:
    """Vertex credentials for the suite, or a skip when ADC is not configured. Missing
    credentials are an environment gap, not a behavior failure, so they skip like a
    missing provider key would.

    Safe to mint once per session even though a Google access token expires (~1h): the
    returned VertexCredentials re-mints the token on access once it goes stale, so a
    test late in a slow run can't get a 401 from a token frozen at session start."""
    try:
        return mint_vertex_credentials()
    except ImportError as exc:
        pytest.skip(f"google-auth not installed; install litellm[extra_proxy]: {exc}")
    except Exception as exc:  # noqa: BLE001 - any ADC failure is the same skip reason
        pytest.skip(
            "Vertex credentials unavailable; run `gcloud auth application-default "
            f"login` or set a service-account env: {exc}"
        )


@pytest.fixture(scope="session")
def vertex_credentials_json() -> str:
    """The raw ADC JSON to register as a deployment's vertex_credentials via
    /model/new. The proxy runs in a container that can't read the host credential
    path, so the content is sent, not the path. Skips when GOOGLE_APPLICATION_CREDENTIALS
    is unset."""
    path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if not path or not Path(path).is_file():
        pytest.skip("set GOOGLE_APPLICATION_CREDENTIALS to a vertex credentials file")
    return Path(path).read_text()


def _costed_passthrough_row(client: PassthroughClient, call_id: str | None) -> SpendLogRow:
    """The passthrough call's SpendLogs row, polled until it carries a cost.

    A 2xx passthrough call that produced no costed row is a hard failure, not a skip:
    a billed Vertex call that LiteLLM did not track is the exact regression #31689
    guards against."""
    assert call_id, "vertex passthrough response had no x-litellm-call-id header"
    rows = client.gateway.poll_logs_for_request_id(call_id, predicate=lambda rs: (rs[0].spend or 0) > 0)
    assert rows, f"no SpendLogs row for vertex passthrough call_id {call_id}"
    row = rows[0]
    assert row.call_type == "pass_through_endpoint", f"unexpected call_type: {row}"
    assert (row.spend or 0) > 0, f"vertex passthrough call was not costed: {row}"
    assert row.status == "success", f"unexpected status: {row}"
    return row


class TestVertexPassthroughSpendTracking:
    def test_vertex_passthrough_nonstreaming_logs_cost(
        self,
        client: PassthroughClient,
        scoped_key: str,
        vertex_credentials: VertexCredentials,
    ) -> None:
        result = client.vertex_generate(
            key=scoped_key,
            access_token=vertex_credentials.access_token,
            project=vertex_credentials.project,
            location=VERTEX_LOCATION,
            model=VERTEX_MODEL,
            text=f"reply with one word {unique_marker()}",
        )
        require_successful_call(result)
        assert '"candidates"' in result.body, f"vertex passthrough returned no candidates: {result.body[:300]}"

        row = _costed_passthrough_row(client, result.call_id)
        assert row.custom_llm_provider == "vertex_ai", f"passthrough spend logged under the wrong provider: {row}"
        assert "gemini" in (row.model or ""), f"unexpected model in spend log: {row}"

    def test_expired_token_is_reminted_for_real_and_still_bills(
        self,
        client: PassthroughClient,
        scoped_key: str,
        vertex_credentials: VertexCredentials,
    ) -> None:
        """The freshness guard, proven end to end against real Google + Vertex, not a
        fake. `invalidate()` drops the cached token to reproduce the state a ~1h expiry
        produces (is_valid -> False) without waiting an hour; reading access_token then
        performs a real ADC token fetch against Google, and that re-minted token still
        has to drive a real, billed Vertex pass-through call."""
        assert vertex_credentials.is_valid(), "fixture handed out an already-stale token"
        vertex_credentials.invalidate()
        assert not vertex_credentials.is_valid(), "invalidate did not clear the token"

        result = client.vertex_generate(
            key=scoped_key,
            access_token=vertex_credentials.access_token,  # real Google refresh happens here
            project=vertex_credentials.project,
            location=VERTEX_LOCATION,
            model=VERTEX_MODEL,
            text=f"reply with one word {unique_marker()}",
        )
        assert vertex_credentials.is_valid(), "stale token was not re-minted on access"
        require_successful_call(result)
        assert '"candidates"' in result.body, f"vertex passthrough returned no candidates: {result.body[:300]}"

        row = _costed_passthrough_row(client, result.call_id)
        assert row.custom_llm_provider == "vertex_ai", f"passthrough spend logged under the wrong provider: {row}"
        assert "gemini" in (row.model or ""), f"unexpected model in spend log: {row}"


# ---- model management (/model/new) --------------------------------------------


class _VertexDeploymentParams(BaseModel):
    model: str
    vertex_project: str
    vertex_location: str
    vertex_credentials: str


class _ModelInfoId(BaseModel):
    id: str


class _ModelNewBody(BaseModel):
    model_name: str
    litellm_params: _VertexDeploymentParams
    model_info: _ModelInfoId


class _ModelNewResponse(BaseModel):
    model_id: str


class _ModelDeleteBody(BaseModel):
    id: str


def _add_vertex_model(client: PassthroughClient, model_name: str, project: str, credentials_json: str) -> str:
    return unwrap(
        client.gateway.transport.post(
            "/model/new",
            headers=client.gateway.transport.master,
            json=_ModelNewBody(
                model_name=model_name,
                litellm_params=_VertexDeploymentParams(
                    model=f"vertex_ai/{VERTEX_MODEL}",
                    vertex_project=project,
                    vertex_location=VERTEX_LOCATION,
                    vertex_credentials=credentials_json,
                ),
                model_info=_ModelInfoId(id=model_name),
            ),
            response_type=_ModelNewResponse,
        )
    ).model_id


def _delete_model(client: PassthroughClient, model_id: str) -> None:
    _ = client.gateway.transport.post(
        "/model/delete",
        headers=client.gateway.transport.master,
        json=_ModelDeleteBody(id=model_id),
        response_type=NoBody,
    )


class TestVertexModelManagement:
    def test_add_vertex_model_via_management_endpoint_is_usable_and_costed(
        self,
        client: PassthroughClient,
        scoped_key: str,
        resources: ResourceManager,
        vertex_credentials: VertexCredentials,
        vertex_credentials_json: str,
    ) -> None:
        """Add a vertex_ai deployment at runtime through /model/new, then prove it is a
        real deployment and not just a stored row: it surfaces on /model/info, a real
        /chat/completions call routes to it, and that call lands a costed vertex_ai
        SpendLogs row. The model is deleted on teardown."""
        model_name = f"e2e-vertex-mgmt-{unique_marker()}"
        model_id = _add_vertex_model(client, model_name, vertex_credentials.project, vertex_credentials_json)
        resources.defer(lambda: _delete_model(client, model_id))

        registered = {entry.model_name for entry in client.gateway.model_info()}
        assert model_name in registered, f"{model_name} absent from /model/info after add"

        chat = unwrap(
            client.gateway.chat(
                scoped_key,
                ChatBody(
                    model=model_name,
                    messages=[ChatMessage(role="user", content=f"reply with one word {unique_marker()}")],
                    max_tokens=16,
                ),
            )
        )
        assert chat.choices and chat.choices[0].message, f"added vertex model returned no completion: {chat}"
        assert chat.id, "chat response carried no id to correlate spend"

        rows = client.gateway.poll_logs_for_request_id(chat.id, predicate=lambda rs: (rs[0].spend or 0) > 0)
        assert rows, f"no costed SpendLogs row for added-model call {chat.id}"
        row = rows[0]
        assert row.custom_llm_provider == "vertex_ai", f"added model billed under the wrong provider: {row}"
        assert "gemini" in (row.model or ""), f"unexpected model in spend log: {row}"
