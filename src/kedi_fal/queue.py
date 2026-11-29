"""One fal request through the queue: submitted once, waited for, cancelled on timeout.

fal_client retries a submission up to ten times, including after a connection error that may
follow the server accepting the job, which can run and bill it twice. So the submission here is a
single POST; the SDK's request handle then polls and fetches the result, which are reads and safe
to retry. A rejected submission (429, an overloaded ingress) raises ``FalHTTPError`` with its
status, so Kedi's own retry policy, which a ``> budget:`` counts, decides whether to try again.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from typing import Any

import httpx
from fal_client import AsyncRequestHandle
from fal_client.auth import fetch_auth_credentials_async

from . import spend
from .request import fetch

QUEUE_URL = "https://queue.fal.run/"
DEFAULT_TIMEOUT = 300.0

transport: httpx.AsyncBaseTransport | None = None
"""The queue's HTTP transport; tests replace it."""

poll_interval = 0.5


class FalHTTPError(Exception):
    """fal refused a request; ``status_code`` is its HTTP status."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"fal returned {status_code}: {message}")
        self.status_code = status_code


class FalSubmissionUnknown(RuntimeError):
    """The submission's connection failed after it was sent; fal may have accepted the job."""


class FalJobCancelled(RuntimeError):
    """The job outlived its time limit and was cancelled; fal may still bill a started job."""


class FalJobFailed(RuntimeError):
    """An accepted job failed, or its answer could not be read; it is not submitted again."""


async def run(
    endpoint_id: str,
    arguments: dict[str, Any],
    *,
    timeout: float | None,
    media: Callable[[dict[str, Any]], Mapping[str, Any]],
) -> tuple[dict[str, Any], bytes, str | None]:
    """Submit one job to ``endpoint_id``; return its result and the bytes of ``media(result)``.

    Once fal has accepted the job, every failure is ``FalJobCancelled`` or ``FalJobFailed``,
    which Kedi's retry policy does not retry: a retry would submit, and bill, a second job.
    """

    limit = DEFAULT_TIMEOUT if timeout is None else float(timeout)
    credentials = await fetch_auth_credentials_async()
    # A client per request: Kedi may call one model from several event loops.
    async with httpx.AsyncClient(
        transport=transport, headers=credentials.as_headers(), timeout=60
    ) as client:
        reserved = await spend.reserve(client, endpoint_id, arguments)
        try:
            handle = await _submit(client, endpoint_id, arguments)
        except FalHTTPError:
            spend.refund(reserved)  # fal ran nothing
            raise
        try:
            result = await asyncio.wait_for(handle.get(interval=poll_interval), limit)
        except TimeoutError:
            await _cancel(handle)
            raise FalJobCancelled(
                f"fal request {handle.request_id} to {endpoint_id} took longer than {limit:g}s "
                "and was cancelled; fal may still bill it if it had started. Raise the timeout "
                "setting for slow endpoints."
            ) from None
        except Exception as exc:
            raise FalJobFailed(f"fal request {handle.request_id} to {endpoint_id}: {exc}") from exc
    try:
        data, media_type = await fetch(media(result))
    except Exception as exc:
        raise FalJobFailed(
            f"fal request {handle.request_id} to {endpoint_id} finished, but its answer could "
            f"not be read: {exc}"
        ) from exc
    return result, data, media_type


async def _submit(client: httpx.AsyncClient, endpoint_id: str, arguments: dict) -> Any:
    try:
        response = await client.post(QUEUE_URL + endpoint_id, json=arguments)
    except httpx.ConnectError as exc:
        # Nothing reached fal: Kedi's retry policy may try again.
        raise FalHTTPError(503, f"could not connect to fal: {exc}") from exc
    except httpx.TransportError as exc:
        raise FalSubmissionUnknown(
            f"the connection to fal failed after the request to {endpoint_id} was sent; it may "
            f"have been accepted and billed, so it is not sent again: {exc}"
        ) from exc
    if response.status_code >= 400:
        raise FalHTTPError(response.status_code, response.text[:500])
    data = response.json()
    return AsyncRequestHandle(
        request_id=data["request_id"],
        response_url=data["response_url"],
        status_url=data["status_url"],
        cancel_url=data["cancel_url"],
        client=client,
    )


async def _cancel(handle: Any) -> None:
    try:
        await handle.cancel()
    except Exception:  # noqa: BLE001 - the timeout is the error to report
        pass
