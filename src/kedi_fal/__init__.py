"""fal models for Kedi: ``> model: fal/<endpoint>`` on the Pydantic AI and LangChain adapters.

``FalModel`` (Pydantic AI) draws images; ``ChatFal`` (LangChain) draws images or speaks.
Each is imported only when used, so a Pydantic AI program needs no LangChain.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .queue import FalHTTPError, FalJobCancelled, FalJobFailed, FalSubmissionUnknown
from .spend import SpendCapExceeded, set_spend_cap, spent

if TYPE_CHECKING:
    from .langchain_model import ChatFal
    from .pydantic_model import FalModel

__all__ = [
    "ChatFal",
    "FalHTTPError",
    "FalModel",
    "FalJobCancelled",
    "FalJobFailed",
    "FalSubmissionUnknown",
    "SpendCapExceeded",
    "set_spend_cap",
    "spent",
]


def __getattr__(name: str) -> Any:
    if name == "FalModel":
        from .pydantic_model import FalModel

        return FalModel
    if name == "ChatFal":
        from .langchain_model import ChatFal

        return ChatFal
    raise AttributeError(name)
