"""``ChatFal``: a fal image or speech endpoint as a LangChain chat model."""

from __future__ import annotations

import base64
from typing import Any, ClassVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from . import queue
from .endpoints import IMAGE_SETTINGS, endpoint
from .request import fal_arguments, user_text_and_media


class ChatFal(BaseChatModel):
    """Draws ``[img: Image]`` or speaks ``[speech: Audio]`` captures with a fal endpoint.

    Kedi builds it from ``> model: fal/<endpoint>``; the endpoint's catalog category decides
    whether it draws or speaks. Each setting is a field, as Kedi sets LangChain settings on a
    copy of the model.
    """

    kedi_settings: ClassVar[frozenset[str]] = IMAGE_SETTINGS
    model: str
    image_size: Any = None
    num_inference_steps: int | None = None
    guidance_scale: float | None = None
    seed: int | None = None
    voice: str | None = None
    timeout: float | None = None
    max_retries: int = 0
    """Each call submits its job once; Kedi's retry policy decides any retry."""

    def __init__(self, **data: Any) -> None:
        kind = endpoint(data["model"]).kind
        output = "image_outputs" if kind == "image" else "audio_outputs"
        data.setdefault(
            "profile", {output: True, "tool_calling": False, "structured_output": False}
        )
        super().__init__(**data)

    @property
    def _llm_type(self) -> str:
        return f"fal:{self.model}"

    def bind_tools(self, tools: Any, **_: Any) -> ChatFal:
        raise NotImplementedError(f"fal/{self.model} takes no tools and no typed output")

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **_: Any):
        raise NotImplementedError("fal models run asynchronously")

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: Any = None,
        run_manager: Any = None,
        **_: Any,
    ) -> ChatResult:
        target = endpoint(self.model)
        # Every setting goes to the endpoint check, so one the endpoint does not take is refused.
        settings: dict[str, Any] = {"seed": self.seed, "voice": self.voice}
        settings.update({name: getattr(self, name) for name in IMAGE_SETTINGS})
        text, media = user_text_and_media(_last_human_text(messages))
        _, data, media_type = await queue.run(
            target.id,
            fal_arguments(target, text, media, settings),
            timeout=self.timeout,
            media=lambda answer: answer["images"][0] if target.kind == "image" else answer["audio"],
        )
        block = {
            "type": target.kind,
            "base64": base64.b64encode(data).decode(),
            "mime_type": media_type or ("image/png" if target.kind == "image" else "audio/wav"),
        }
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=[block]))])


def _last_human_text(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            if isinstance(message.content, str):
                return message.content
            return "".join(
                block.get("text", "") for block in message.content if isinstance(block, dict)
            )
    return ""
