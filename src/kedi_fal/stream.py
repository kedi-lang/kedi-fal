"""Streamed speech: ``[speech: Stream[Audio]] <<`` through an endpoint's ``/stream`` route.

The route answers with the audio itself as a streamed HTTP body, not server-sent events, so it is
read with httpx: one POST, then the body's chunks as they arrive. Kedi re-frames PCM chunks at
sample boundaries and joins them into the call's value. The spend cap reserves the request as the
queue does, and Kedi closes the stream, and with it the connection, when the call ends early.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Mapping
from typing import TYPE_CHECKING, Any

import httpx
from fal_client.auth import fetch_auth_credentials_async

from . import spend
from .endpoints import Endpoint
from .queue import DEFAULT_TIMEOUT, FalHTTPError, FalSubmissionUnknown

if TYPE_CHECKING:
    from kedi.streams import AudioChunk

transport: httpx.AsyncBaseTransport | None = None
"""The stream's HTTP transport; tests replace it."""


async def speak(
    endpoint: Endpoint, arguments: Mapping[str, Any], *, timeout: float | None
) -> AsyncGenerator[AudioChunk, None]:
    """Stream ``endpoint``'s speech for ``arguments``, as chunks of any size.

    A request fal never received (no connection, or a refusal such as 429) raises
    ``FalHTTPError``, which Kedi's retry policy may retry, and is refunded under the cap. Once fal
    has the request, a broken connection is ``FalSubmissionUnknown``: it is not sent again, since
    fal may bill it.
    """

    from kedi.streams import AudioChunk

    stream = endpoint.speech_stream
    assert stream is not None, "only an endpoint with a /stream route streams"
    body = {**arguments, **stream.arguments}
    limit = DEFAULT_TIMEOUT if timeout is None else float(timeout)
    credentials = await fetch_auth_credentials_async()
    # A client per request: Kedi may call one model from several event loops.
    async with httpx.AsyncClient(
        transport=transport,
        headers=credentials.as_headers(),
        timeout=httpx.Timeout(60, read=limit),
    ) as client:
        reserved = await spend.reserve(client, endpoint.id, body)
        try:
            async with client.stream("POST", stream.url, json=body) as response:
                if response.status_code >= 400:
                    await response.aread()
                    spend.refund(reserved)  # fal ran nothing
                    raise FalHTTPError(response.status_code, response.text[:500])
                async for data in response.aiter_bytes():
                    if data:
                        yield AudioChunk(data, stream.sample_rate, stream.format)
        except httpx.ConnectError as exc:
            spend.refund(reserved)  # nothing reached fal
            raise FalHTTPError(503, f"could not connect to fal: {exc}") from exc
        except httpx.TransportError as exc:
            raise FalSubmissionUnknown(
                f"the connection to fal failed after the request to {endpoint.id} was sent; it "
                f"may have been accepted and billed, so it is not sent again: {exc}"
            ) from exc
