"""A Kedi call as fal arguments, and fal's media answer as bytes."""

from __future__ import annotations

import base64
from collections.abc import Mapping
from typing import Any

import httpx

from .endpoints import Endpoint

transport: httpx.AsyncBaseTransport | None = None
"""The transport media downloads use; tests replace it."""


def user_text_and_media(fallback_text: str) -> tuple[str, list[Any]]:
    """The user's prompt and its attachments, from Kedi's rendering of the call in progress.

    Kedi's rendered ``user`` text is the prompt alone: no instructions, and no attachment list,
    which an image model would otherwise draw. Outside a Kedi call, the framework's last user
    text is all there is.
    """

    from kedi.agent_adapter import current_request, has_current_request

    if not has_current_request():
        return fallback_text, []
    rendered = current_request().render()
    return rendered.user, [attachment.media for attachment in rendered.media]


def fal_arguments(
    endpoint: Endpoint, text: str, media: list[Any], settings: Mapping[str, Any]
) -> dict[str, Any]:
    """The JSON a fal endpoint takes for ``text``, its attachments and the call's settings."""

    arguments: dict[str, Any] = {endpoint.text_field: text}
    if media:
        if any(item.kind != "image" for item in media) or endpoint.image_field is None:
            raise ValueError(
                f"fal endpoint {endpoint.id} takes no attachments; use an image-to-image "
                "endpoint to edit an image"
            )
        urls = [media_url(item) for item in media]
        if endpoint.image_field == "image_url":
            if len(urls) != 1:
                raise ValueError(f"fal endpoint {endpoint.id} edits one image, got {len(urls)}")
            arguments["image_url"] = urls[0]
        else:
            arguments["image_urls"] = urls
    for name, value in settings.items():
        if value is None:
            continue
        if name not in endpoint.inputs:
            raise ValueError(f"fal endpoint {endpoint.id} takes no {name} setting")
        arguments[name] = value
    # One image per call, so the spend cap's per-image price is the call's price, and the media
    # inline in the answer when the endpoint can, without a separate download.
    if "num_images" in endpoint.inputs:
        arguments["num_images"] = 1
    if "sync_mode" in endpoint.inputs:
        arguments["sync_mode"] = True
    return arguments


def media_url(media: Any) -> str:
    if media.url:
        return media.url
    if media.data is None:
        raise ValueError(f"fal cannot read {media.name or 'an attachment'} held as a provider file")
    encoded = base64.b64encode(media.data).decode()
    return f"data:{media.media_type or 'application/octet-stream'};base64,{encoded}"


async def fetch(file: Mapping[str, Any]) -> tuple[bytes, str | None]:
    """A fal file object's bytes and media type: a data URI decoded, a URL downloaded."""

    url = str(file["url"])
    content_type = file.get("content_type")
    if url.startswith("data:"):
        header, _, payload = url.partition(",")
        return base64.b64decode(payload), header[5:].split(";")[0] or content_type
    async with httpx.AsyncClient(transport=transport, timeout=120) as client:
        response = await client.get(url)
        response.raise_for_status()
    return response.content, content_type or response.headers.get("content-type")
