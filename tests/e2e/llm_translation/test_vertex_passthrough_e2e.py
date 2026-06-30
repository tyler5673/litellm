"""Live e2e: a native Vertex AI generateContent call over the proxy's /vertex_ai
passthrough is forwarded to Vertex and still logged as a costed SpendLogs row.

Ports the de-flake of the SDK-based spend test (#31689). That test configured the
vertexai SDK with an api_endpoint override pointing at the proxy, but the SDK
intermittently ignored the override and billed the public Vertex endpoint directly,
so the request never reached LiteLLM and no spend was ever recorded; the bypass, not
logging lag, was the flake. Driving raw HTTP through the shared transport always
reaches the proxy, which is exactly the property the harness already guarantees, so
the only residual nondeterminism is the ~60s async spend flush the poll absorbs.

Auth mirrors the vertexai SDK's split: the litellm virtual key travels in
x-litellm-api-key for proxy auth and spend attribution, and a Google access token
minted from ADC travels in Authorization. Because the proxy holds no credentials for
this project + region (VERTEX_LOCATION is deliberately not configured in the gateway
model_list), it forwards that token straight to Vertex.

Asserts both sides of the promise: the forward succeeds (2xx with a candidate) and
the costed row lands (call_type pass_through_endpoint, vertex_ai provider, a gemini
model, spend > 0), correlated by the x-litellm-call-id header.
"""

import os

import pytest

from e2e_config import unique_marker
from e2e_http import require_successful_call
from models import SpendLogRow
from passthrough_client import PassthroughClient
from vertex_auth import VertexCredentials

pytestmark = pytest.mark.e2e

VERTEX_MODEL = "gemini-2.5-flash"

# A region the gateway model_list configures no vertex deployment for, so the proxy
# has no credentials of its own for it and forwards the caller's Authorization bearer
# to Vertex (the passthrough path #31689 exercises). Picking a configured region
# instead would make the proxy mint its own token and ignore the one under test.
VERTEX_LOCATION = os.environ.get("VERTEXAI_LOCATION", "us-east5")


def _costed_row(client: PassthroughClient, call_id: str | None) -> SpendLogRow:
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

        row = _costed_row(client, result.call_id)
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

        row = _costed_row(client, result.call_id)
        assert row.custom_llm_provider == "vertex_ai", f"passthrough spend logged under the wrong provider: {row}"
        assert "gemini" in (row.model or ""), f"unexpected model in spend log: {row}"
