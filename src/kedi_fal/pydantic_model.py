"""``FalImageModel``: a fal image endpoint as a Pydantic AI model."""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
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

from . import queue
from .endpoints import IMAGE_SETTINGS, endpoint
from .request import fal_arguments, user_text_and_media


class FalImageModel(Model):
    """Draws ``[img: Image] << …`` captures with a fal text-to-image or image-to-image endpoint.

    Kedi builds it from ``> model: fal/<endpoint>``. It takes no tools and answers no text or
    typed captures. Speech endpoints run on LangChain (``ChatFal``): Kedi's Pydantic AI speech
    goes through realtime models.
    """

    kedi_settings: ClassVar[frozenset[str]] = IMAGE_SETTINGS
    max_retries = 0
    """Each call submits its job once; Kedi's retry policy decides any retry."""

    def __init__(self, *, model: str) -> None:
        self.endpoint = endpoint(model)
        if self.endpoint.kind != "image":
            raise ValueError(
                f"fal endpoint {model} speaks; run fal speech on LangChain (> adapter: langchain)"
            )
        super().__init__(
            profile=ModelProfile(
                supports_tools=False,
                supports_image_output=True,
                supports_json_schema_output=False,
                supports_json_object_output=False,
            )
        )

    @property
    def model_name(self) -> str:
        return self.endpoint.id

    @property
    def system(self) -> str:
        return "fal"

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        if not model_request_parameters.allow_image_output:
            raise UserError(
                f"fal/{self.endpoint.id} draws images: capture an image, for example "
                "[img: Image] << Draw a cat."
            )
        settings: dict[str, Any] = dict(model_settings or {})
        chosen = {name: settings[name] for name in (*IMAGE_SETTINGS, "seed") if name in settings}
        text, media = user_text_and_media(_last_user_text(messages))
        result, data, media_type = await queue.run(
            self.endpoint.id,
            fal_arguments(self.endpoint, text, media, chosen),
            timeout=settings.get("timeout"),
            media=lambda answer: answer["images"][0],
        )
        return ModelResponse(
            parts=[FilePart(content=BinaryImage(data=data, media_type=media_type or "image/png"))],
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
