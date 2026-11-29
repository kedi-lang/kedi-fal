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


DEFAULT_OWNER = "fal-ai"
"""The owner of nearly every fal endpoint, so ``fal/flux/schnell`` names ``fal-ai/flux/schnell``."""


@cache
def endpoint(name: str) -> Endpoint:
    """The endpoint ``fal/<name>`` selects; raises ValueError for one Kedi cannot use.

    ``name`` is an endpoint id without its ``fal-ai/`` owner, or a whole id for another owner:
    ``flux/schnell`` is ``fal-ai/flux/schnell``, and a name with no ``fal-ai`` endpoint is taken
    as written. A blocking catalog read, made when Kedi builds the model and cached for the
    process.
    """

    if not name or name != name.strip() or "://" in name:
        raise ValueError(f"fal/{name}: name a fal endpoint, such as fal/flux/schnell")
    owned = name.startswith(f"{DEFAULT_OWNER}/")
    for endpoint_id in [name] if owned else [f"{DEFAULT_OWNER}/{name}", name]:
        entry = _catalog_entry(endpoint_id)
        if entry is not None:
            break
    else:
        raise ValueError(f"fal has no endpoint {name!r}")
    category = (entry.get("metadata") or {}).get("category")
    kind = _KINDS.get(str(category))
    if kind is None:
        raise ValueError(
            f"fal endpoint {endpoint_id!r} is {category!r}; Kedi's fal models draw images and "
            "speak, so use a text-to-image, image-to-image or text-to-speech endpoint"
        )
    return Endpoint(endpoint_id, kind, _input_fields(entry.get("openapi") or {}))


def _catalog_entry(endpoint_id: str) -> dict | None:
    with httpx.Client(transport=transport, timeout=30) as client:
        response = client.get(
            CATALOG_URL, params={"endpoint_id": endpoint_id, "expand": "openapi-3.0"}
        )
        response.raise_for_status()
    models = response.json().get("models") or []
    return next((m for m in models if m.get("endpoint_id") == endpoint_id), None)


def _input_fields(openapi: dict) -> frozenset[str]:
    schemas = (openapi.get("components") or {}).get("schemas") or {}
    for name, schema in schemas.items():
        if name.endswith("Input"):
            return frozenset((schema.get("properties") or {}).keys())
    return frozenset()
