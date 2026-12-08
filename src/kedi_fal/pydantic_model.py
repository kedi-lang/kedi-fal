"""``FalModel``: a fal image or speech endpoint as a Pydantic AI model."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable, Mapping
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    BinaryContent,
    BinaryImage,
    FilePart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ModelSettings

from . import queue, stream
from .endpoints import IMAGE_SETTINGS, endpoint
from .request import fal_arguments, user_text_and_media

if TYPE_CHECKING:
    from kedi.streams import AudioChunk


class FalModel(Model):
    """A fal image or speech endpoint as a Pydantic AI model.

    Kedi builds it from ``> model: fal/<endpoint>``; the endpoint's catalog category decides what
    it does. An image endpoint draws ``[img: Image] <<`` captures; a speech endpoint sets
    ``kedi_speech``, so ``[speech: Audio] <<`` calls it with one request; where the catalog lists
    a ``/stream`` route, ``[speech: Stream[Audio]] <<`` streams through ``kedi_speech_stream``.
    It takes no tools and answers no text or typed captures.
    """

    kedi_settings: ClassVar[frozenset[str]] = IMAGE_SETTINGS
    max_retries = 0
    """Each call submits its job once; Kedi's retry policy decides any retry."""

    def __init__(self, *, model: str) -> None:
        self.endpoint = endpoint(model)
        self.kedi_speech = self.endpoint.kind == "audio"
        super().__init__(
            profile=ModelProfile(
                supports_tools=False,
                supports_image_output=self.endpoint.kind == "image",
                supports_json_schema_output=False,
                supports_json_object_output=False,
            )
        )

    @property
    def model_name(self) -> str:
        return self.endpoint.id

    @property
    def kedi_speech_stream(
        self,
    ) -> Callable[..., AsyncGenerator[AudioChunk, None]] | None:
        """Kedi's streamed speech method, on an endpoint the catalog lists a ``/stream`` route for;
        ``None`` elsewhere, so Kedi refuses ``Stream[Audio]`` before any request."""

        return None if self.endpoint.speech_stream is None else self._speak_streamed

    async def _speak_streamed(
        self, prompt: str, *, instructions: str | None, settings: Mapping[str, Any]
    ) -> AsyncGenerator[AudioChunk, None]:
        chosen = {name: settings[name] for name in ("seed", "voice") if name in settings}
        text, media = user_text_and_media(prompt)
        async for chunk in stream.speak(
            self.endpoint,
            fal_arguments(self.endpoint, text, media, chosen),
            timeout=settings.get("timeout"),
        ):
            yield chunk

    @property
    def system(self) -> str:
        return "fal"

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        kind = self.endpoint.kind
        if kind == "image" and not model_request_parameters.allow_image_output:
            raise UserError(
                f"fal/{self.endpoint.id} draws images: capture an image, for example "
                "[img: Image] << Draw a cat."
            )
        if kind == "audio" and model_request_parameters.allow_text_output:
            raise UserError(
                f"fal/{self.endpoint.id} speaks: capture audio, for example "
                "[speech: Audio] << Read this aloud."
            )
        settings: dict[str, Any] = dict(model_settings or {})
        chosen = {
            name: settings[name] for name in (*IMAGE_SETTINGS, "seed", "voice") if name in settings
        }
        text, media = user_text_and_media(_last_user_text(messages))
        result, data, media_type = await queue.run(
            self.endpoint.id,
            fal_arguments(self.endpoint, text, media, chosen),
            timeout=settings.get("timeout"),
            media=lambda answer: answer["images"][0] if kind == "image" else answer["audio"],
        )
        content = (
            BinaryImage(data=data, media_type=media_type or "image/png")
            if kind == "image"
            else BinaryContent(data=data, media_type=media_type or "audio/wav")
        )
        return ModelResponse(
            parts=[FilePart(content=content)],
            model_name=self.endpoint.id,
            provider_name="fal",
            provider_details={"seed": result.get("seed")},
        )


def _last_user_text(messages: list[ModelMessage]) -> str:
    for message in reversed(messages):
        if not isinstance(message, ModelRequest):
            continue
        texts = [
            item
            for part in message.parts
            if isinstance(part, UserPromptPart)
            for item in ([part.content] if isinstance(part.content, str) else part.content)
            if isinstance(item, str)
        ]
        if texts:
            return "\n".join(texts)
    return ""
