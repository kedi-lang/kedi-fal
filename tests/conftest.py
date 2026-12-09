"""A fake fal behind httpx.MockTransport: the catalog, the queue and its media.

Tests see every HTTP request kedi-fal makes, so they check the real sequence: one submission,
status polls, the result fetch, and a cancel on timeout.
"""

from __future__ import annotations

import base64
import io
import json
import struct
import wave
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest

from kedi_fal import endpoints, queue, request, spend, stream

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def _wav() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(24000)
        out.writeframes(struct.pack("<h", 0) * 240)
    return buffer.getvalue()


WAV = _wav()

IMAGE_INPUTS = [
    "prompt", "image_size", "num_inference_steps", "guidance_scale", "seed", "num_images",
    "sync_mode",
]  # fmt: skip
CATALOG = {
    "fal-ai/flux/schnell": ("text-to-image", IMAGE_INPUTS),
    "fal-ai/flux-kontext/dev": ("image-to-image", [*IMAGE_INPUTS, "image_url"]),
    "fal-ai/nano-banana/edit": ("image-to-image", ["prompt", "image_urls", "num_images"]),
    "fal-ai/kokoro/american-english": ("text-to-audio", ["prompt", "voice", "speed"]),
    "fal-ai/veo3": ("text-to-video", ["prompt"]),
    "bria/text-to-image/3.2": ("text-to-image", ["prompt", "seed"]),
    # Speech endpoints with a /stream route, each asking for PCM its own way (fal's catalog).
    "xai/tts/v1": (
        "text-to-speech",
        {
            "text": {},
            "voice": {},
            "output_format": {
                "type": "object",
                "properties": {
                    "codec": {"enum": ["mp3", "wav", "pcm"]},
                    "sample_rate": {"enum": [16000, 24000, 48000], "default": 24000},
                },
            },
        },
    ),
    "elevenlabs/tts/eleven-v4-turbo": (
        "text-to-speech",
        {"text": {}, "voice": {}, "output_format": {"enum": ["mp3_44100_128", "pcm_16000"]}},
    ),
    "fal-ai/minimax/speech-2.8-turbo": (
        "text-to-speech",
        {
            "prompt": {},
            "audio_setting": {"$ref": "#/components/schemas/AudioSetting"},
            "output_format": {"enum": ["url", "hex"]},  # how the file is delivered, not audio
        },
    ),
    "fal-ai/elevenlabs/tts/turbo-v2.5": ("text-to-speech", ["text", "voice"]),
}
STREAMED = {
    "xai/tts/v1",
    "elevenlabs/tts/eleven-v4-turbo",
    "fal-ai/minimax/speech-2.8-turbo",
    "fal-ai/elevenlabs/tts/turbo-v2.5",
}
AUDIO_SETTING = {
    "type": "object",
    "properties": {
        "sample_rate": {"enum": [16000, 24000, 32000]},
        "channel": {"enum": [1, 2]},
        "format": {"enum": ["mp3", "pcm", "flac"]},
    },
}


def catalog_entry(endpoint_id: str) -> dict[str, Any]:
    category, inputs = CATALOG[endpoint_id]
    properties = inputs if isinstance(inputs, dict) else {name: {} for name in inputs}
    schema = {"type": "object", "properties": properties}
    metadata: dict[str, Any] = {"category": category}
    if endpoint_id in STREAMED:
        metadata["stream_url"] = f"https://fal.run/{endpoint_id}/stream"
    schemas = {"FalInput": schema, "FalOutput": {}, "AudioSetting": AUDIO_SETTING}
    return {
        "endpoint_id": endpoint_id,
        "metadata": metadata,
        "openapi": {"components": {"schemas": schemas}},
    }


class _Body(httpx.AsyncByteStream):
    """A streamed response body, in the chunks given."""

    def __init__(self, chunks: list[bytes], error: Exception | None, closed: list[bool]) -> None:
        self.chunks, self.error, self.closed = chunks, error, closed

    async def __aiter__(self):  # type: ignore[override]
        for chunk in self.chunks:
            yield chunk
        if self.error is not None:
            raise self.error

    async def aclose(self) -> None:
        self.closed.append(True)


@dataclass
class FakeFal:
    """The queue's state; ``answer`` builds a job's result from its arguments."""

    calls: list[httpx.Request] = field(default_factory=list)
    submit_status: int = 200
    submit_error: Exception | None = None
    complete: bool = True
    image_as_url: bool = False
    result_status: int = 200
    cdn_error: Exception | None = None
    price: dict[str, Any] | None = None
    speech: list[bytes] = field(default_factory=lambda: [b"\x01\x02\x03", b"\x04", b"\x05\x06\x07"])
    stream_status: int = 200
    stream_error: Exception | None = None
    stream_send_error: Exception | None = None
    stream_closed: list[bool] = field(default_factory=list)

    def streamed(self) -> list[dict[str, Any]]:
        return [
            json.loads(call.content)
            for call in self.calls
            if call.method == "POST" and call.url.host == "fal.run"
        ]

    def submissions(self) -> list[dict[str, Any]]:
        return [
            json.loads(call.content)
            for call in self.calls
            if call.method == "POST" and call.url.host == "queue.fal.run"
        ]

    def paths(self) -> list[str]:
        return [f"{call.method} {call.url.path}" for call in self.calls]

    def handle(self, call: httpx.Request) -> httpx.Response:
        self.calls.append(call)
        host, path = call.url.host, call.url.path
        if host == "api.fal.ai" and path == "/v1/models":
            endpoint_id = call.url.params["endpoint_id"]
            if endpoint_id not in CATALOG:
                # As fal answers it: an id it does not know is a 404, not an empty list.
                return httpx.Response(404, json={"detail": f"{endpoint_id} not found"})
            return httpx.Response(200, json={"models": [catalog_entry(endpoint_id)]})
        if host == "api.fal.ai" and path == "/v1/models/pricing":
            if self.price is None:
                return httpx.Response(401, json={"error": "API key authentication required"})
            return httpx.Response(200, json={"prices": [self.price]})
        if host == "fal.run":
            assert call.url.path.endswith("/stream"), call.url
            if self.stream_send_error is not None:
                raise self.stream_send_error
            if self.stream_status != 200:
                return httpx.Response(self.stream_status, text="rejected")
            # fal labels some PCM as audio/mpeg; kedi-fal takes the format from its request.
            body = _Body(self.speech, self.stream_error, self.stream_closed)
            return httpx.Response(200, stream=body, headers={"content-type": "audio/mpeg"})
        if host == "cdn.fal.test":
            if self.cdn_error is not None:
                raise self.cdn_error
            return httpx.Response(200, content=PNG, headers={"content-type": "image/png"})
        assert host == "queue.fal.run", call.url
        base = "https://queue.fal.run/req/123"
        if call.method == "POST":
            if self.submit_error is not None:
                raise self.submit_error
            if self.submit_status != 200:
                return httpx.Response(self.submit_status, text="rejected")
            return httpx.Response(
                200,
                json={
                    "request_id": "123",
                    "response_url": base,
                    "status_url": base + "/status",
                    "cancel_url": base + "/cancel",
                },
            )
        if path.endswith("/status"):
            status = "COMPLETED" if self.complete else "IN_PROGRESS"
            return httpx.Response(200, json={"status": status, "logs": []})
        if path.endswith("/cancel"):
            return httpx.Response(202, json={"status": "CANCELLATION_REQUESTED"})
        if self.result_status != 200:
            return httpx.Response(self.result_status, json={"detail": "the job failed"})
        return httpx.Response(200, json=self.result())

    def result(self) -> dict[str, Any]:
        submitted = [c for c in self.calls if c.method == "POST" and c.url.host == "queue.fal.run"]
        if "kokoro" in submitted[-1].url.path:
            wav = base64.b64encode(WAV).decode()
            return {"audio": {"url": f"data:audio/wav;base64,{wav}", "content_type": "audio/wav"}}
        url = (
            "https://cdn.fal.test/cat.png"
            if self.image_as_url
            else "data:image/png;base64," + base64.b64encode(PNG).decode()
        )
        return {"images": [{"url": url, "content_type": "image/png"}], "seed": 7}


@pytest.fixture
def fal(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeFal]:
    fake = FakeFal()
    monkeypatch.setenv("FAL_KEY", "test-key")
    monkeypatch.delenv("KEDI_FAL_MAX_SPEND_USD", raising=False)
    monkeypatch.setattr(endpoints, "transport", httpx.MockTransport(fake.handle))
    monkeypatch.setattr(queue, "transport", httpx.MockTransport(fake.handle))
    monkeypatch.setattr(request, "transport", httpx.MockTransport(fake.handle))
    monkeypatch.setattr(stream, "transport", httpx.MockTransport(fake.handle))
    monkeypatch.setattr(queue, "poll_interval", 0.01)
    endpoints.endpoint.cache_clear()
    spend.set_spend_cap(None)
    monkeypatch.setattr(spend, "_spent", 0.0)
    monkeypatch.setattr(spend, "_prices", {})
    yield fake
    endpoints.endpoint.cache_clear()
    spend.set_spend_cap(None)
