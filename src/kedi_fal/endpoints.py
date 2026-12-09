"""What a fal endpoint makes and takes, from fal's public model catalog.

The catalog needs no key. Kedi builds a model when a program selects it, so a wrong endpoint, a
video model or a setting the endpoint does not take is refused before any paid request.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from typing import Any, Literal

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


SPEECH_SAMPLE_RATE = 24000
"""The rate streamed PCM is asked for, where the endpoint offers it."""


@dataclass(frozen=True)
class SpeechStream:
    """How an endpoint streams speech: its ``/stream`` route, the arguments that ask for PCM where
    it offers PCM, and the format and sample rate its chunks then come in."""

    url: str
    arguments: Mapping[str, Any] = field(hash=False)
    format: Literal["pcm16", "mp3"]
    sample_rate: int


@dataclass(frozen=True)
class Endpoint:
    """A fal endpoint: what it makes and the input fields it takes."""

    id: str
    kind: OutputKind
    inputs: frozenset[str]
    speech_stream: SpeechStream | None = None
    """For a speech endpoint the catalog lists a ``/stream`` route for (``metadata.stream_url``)."""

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
    openapi = entry.get("openapi") or {}
    stream_url = (entry.get("metadata") or {}).get("stream_url")
    streams = kind == "audio" and isinstance(stream_url, str) and stream_url.startswith("https://")
    return Endpoint(
        endpoint_id,
        kind,
        _input_fields(openapi),
        _speech_stream(stream_url, openapi) if streams else None,
    )


def _catalog_entry(endpoint_id: str) -> dict | None:
    with httpx.Client(transport=transport, timeout=30) as client:
        response = client.get(
            CATALOG_URL, params={"endpoint_id": endpoint_id, "expand": "openapi-3.0"}
        )
    if response.status_code == 404:
        return None  # fal does not know the id: ``fal/xai/tts/v1`` is then tried as written.
    response.raise_for_status()
    models = response.json().get("models") or []
    return next((m for m in models if m.get("endpoint_id") == endpoint_id), None)


def _input_fields(openapi: dict) -> frozenset[str]:
    return frozenset(_input_properties(openapi))


def _input_properties(openapi: dict) -> dict[str, Any]:
    schemas = (openapi.get("components") or {}).get("schemas") or {}
    for name, schema in schemas.items():
        if name.endswith("Input"):
            return {
                key: _resolved(schemas, value)
                for key, value in (schema.get("properties") or {}).items()
            }
    return {}


def _resolved(schemas: dict, schema: Any) -> dict:
    """A property's schema with its ``$ref`` (or a lone ``allOf``) followed."""

    for _ in range(8):
        if not isinstance(schema, dict):
            return {}
        if "$ref" in schema:
            schema = schemas.get(str(schema["$ref"]).rsplit("/", 1)[-1])
        elif len(schema.get("allOf") or ()) == 1:
            schema = schema["allOf"][0]
        else:
            return schema
    return {}


def _speech_stream(url: str, openapi: dict) -> SpeechStream:
    """The endpoint's stream, in 24 kHz PCM where its input schema offers PCM, else MP3.

    Endpoints ask for PCM in their own ways, read from the schema's enums: an ``output_format``
    object with a ``codec`` (xAI), an ``output_format`` such as ``pcm_24000`` (ElevenLabs v4) or
    an ``audio_setting`` object with a ``format`` (MiniMax). The format comes from the request,
    never from the stream's content type, which some endpoints mislabel.
    """

    properties = _input_properties(openapi)
    output_format = properties.get("output_format") or {}
    nested = output_format.get("properties") or {}
    if "pcm" in _enum(nested.get("codec")):
        rate = _rate(nested.get("sample_rate"))
        return SpeechStream(
            url, {"output_format": {"codec": "pcm", "sample_rate": rate}}, "pcm16", rate
        )
    named = [value for value in _enum(output_format) if str(value).startswith("pcm_")]
    if named:
        rates = {
            int(str(value).removeprefix("pcm_")): value
            for value in named
            if str(value)[4:].isdigit()
        }
        rate = SPEECH_SAMPLE_RATE if SPEECH_SAMPLE_RATE in rates else max(rates)
        return SpeechStream(url, {"output_format": rates[rate]}, "pcm16", rate)
    setting = (properties.get("audio_setting") or {}).get("properties") or {}
    if "pcm" in _enum(setting.get("format")):
        rate = _rate(setting.get("sample_rate"))
        arguments = {
            "format": "pcm",
            "sample_rate": rate,
            **({"channel": 1} if "channel" in setting else {}),
        }
        return SpeechStream(url, {"audio_setting": arguments}, "pcm16", rate)
    # MP3 chunks are opaque slices; their rate is the stream's own, so this one is nominal.
    return SpeechStream(url, {}, "mp3", 44100)


def _enum(schema: Any) -> list[Any]:
    if not isinstance(schema, dict):
        return []
    values = list(schema.get("enum") or ())
    for option in schema.get("anyOf") or ():
        values.extend(_enum(option))
    return values


def _rate(schema: Any) -> int:
    rates = [value for value in _enum(schema) if type(value) is int]
    return SPEECH_SAMPLE_RATE if not rates or SPEECH_SAMPLE_RATE in rates else max(rates)
