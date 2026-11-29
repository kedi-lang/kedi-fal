"""What a fal endpoint makes and takes, from fal's public model catalog.

The catalog needs no key. Kedi builds a model when a program selects it, so a wrong endpoint, a
video model or a setting the endpoint does not take is refused before any paid request.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Literal

import httpx

CATALOG_URL = "https://api.fal.ai/v1/models"

OutputKind = Literal["image", "audio"]

IMAGE_SETTINGS = frozenset({"image_size", "num_inference_steps", "guidance_scale"})
"""The settings fal image endpoints take beyond Kedi's own (``seed``, ``timeout``)."""

_KINDS: dict[str, OutputKind] = {
    "text-to-image": "image",
    "image-to-image": "image",
    "text-to-speech": "audio",
    "text-to-audio": "audio",
}

transport: httpx.BaseTransport | None = None
"""The catalog's HTTP transport; tests replace it."""


@dataclass(frozen=True)
class Endpoint:
    """A fal endpoint: what it makes and the input fields it takes."""

    id: str
    kind: OutputKind
    inputs: frozenset[str]

    @property
    def text_field(self) -> str:
        """The input that carries the user's text."""
        return "prompt" if "prompt" in self.inputs or "text" not in self.inputs else "text"

    @property
    def image_field(self) -> str | None:
        """The input an edit endpoint takes its images in, if any."""
        return next((name for name in ("image_urls", "image_url") if name in self.inputs), None)


@cache
def endpoint(endpoint_id: str) -> Endpoint:
    """The catalog entry for ``endpoint_id``; raises ValueError for one Kedi cannot use.

    A blocking request, made when Kedi builds the model and cached for the process: at most one
    catalog read per endpoint.
    """

    if not endpoint_id or endpoint_id != endpoint_id.strip() or "://" in endpoint_id:
        raise ValueError(f"fal/{endpoint_id}: name a fal endpoint, such as fal/fal-ai/flux/schnell")
    with httpx.Client(transport=transport, timeout=30) as client:
        response = client.get(
            CATALOG_URL, params={"endpoint_id": endpoint_id, "expand": "openapi-3.0"}
        )
        response.raise_for_status()
    models = response.json().get("models") or []
    entry = next((m for m in models if m.get("endpoint_id") == endpoint_id), None)
    if entry is None:
        raise ValueError(f"fal has no endpoint {endpoint_id!r}")
    category = (entry.get("metadata") or {}).get("category")
    kind = _KINDS.get(str(category))
    if kind is None:
        raise ValueError(
            f"fal endpoint {endpoint_id!r} is {category!r}; Kedi's fal models draw images and "
            "speak, so use a text-to-image, image-to-image or text-to-speech endpoint"
        )
    return Endpoint(endpoint_id, kind, _input_fields(entry.get("openapi") or {}))


def _input_fields(openapi: dict) -> frozenset[str]:
    schemas = (openapi.get("components") or {}).get("schemas") or {}
    for name, schema in schemas.items():
        if name.endswith("Input"):
            return frozenset((schema.get("properties") or {}).keys())
    return frozenset()
