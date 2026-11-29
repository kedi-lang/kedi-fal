"""An optional cap on what this process spends on fal.

fal's client has no spending limit; the account's only hard limit is its credit balance. Set
``KEDI_FAL_MAX_SPEND_USD`` (or call ``set_spend_cap``) and each request first reads its endpoint's
price and adds the request's cost to the running total, refusing it, before submission, when the
total would pass the cap. The cost is an upper bound: megapixels from the requested size (the
largest named size when none is given), characters from the prompt, each rounded up. The cap
fails closed: a price that cannot be read, or one charged per a unit it cannot estimate before
the request (seconds, say), refuses the request.
"""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import httpx

PRICING_URL = "https://api.fal.ai/v1/models/pricing"
_PER_REQUEST_UNITS = frozenset({"image", "images", "request", "requests", "call", "calls"})

_cap: float | None = None
_spent = 0.0
_prices: dict[str, Price] = {}
# A thread lock: the total is shared by every event loop in the process.
_lock = threading.Lock()


class SpendCapExceeded(ValueError):
    """A request would pass the spend cap, or its cost cannot be known under the cap."""


def set_spend_cap(usd: float | None) -> None:
    """Cap this process's fal spending at ``usd`` dollars; None removes the cap."""

    global _cap
    if usd is not None and usd < 0:
        raise ValueError("the fal spend cap must be zero or more dollars")
    _cap = usd


def spent() -> float:
    """Dollars this process has committed to fal requests under the cap."""
    return _spent


def _active_cap() -> float | None:
    if _cap is not None:
        return _cap
    value = os.environ.get("KEDI_FAL_MAX_SPEND_USD")
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        raise SpendCapExceeded(
            f"KEDI_FAL_MAX_SPEND_USD must be a number of dollars, not {value!r}"
        ) from None


async def reserve(
    client: httpx.AsyncClient, endpoint_id: str, arguments: Mapping[str, Any]
) -> float:
    """Add one request's estimated cost to the total, or refuse it; return the amount added."""

    global _spent
    cap = _active_cap()
    if cap is None:
        return 0.0
    price = _prices.get(endpoint_id)
    if price is None:
        price = _prices[endpoint_id] = await _unit_price(client, endpoint_id)
    cost = price.unit_price * _units(price, endpoint_id, arguments)
    with _lock:
        if _spent + cost > cap:
            raise SpendCapExceeded(
                f"a request to {endpoint_id} (up to ${cost:g}) would bring this process's fal "
                f"spending to ${_spent + cost:g}, past the ${cap:g} cap"
            )
        _spent += cost
    return cost


def refund(amount: float) -> None:
    """Take back a reservation for a request fal refused before running it."""

    global _spent
    with _lock:
        _spent = max(0.0, _spent - amount)


@dataclass(frozen=True)
class Price:
    unit_price: float
    unit: str


# fal's named image sizes, in pixels; an endpoint's own default is not known, so a request
# without a size is counted as the largest named size.
_IMAGE_SIZES = {
    "square_hd": (1024, 1024),
    "square": (512, 512),
    "portrait_4_3": (768, 1024),
    "portrait_16_9": (576, 1024),
    "landscape_4_3": (1024, 768),
    "landscape_16_9": (1024, 576),
}


def _units(price: Price, endpoint_id: str, arguments: Mapping[str, Any]) -> int:
    """How many of the price's units one request uses at most, rounded up."""

    if price.unit in _PER_REQUEST_UNITS:
        return 1
    if price.unit in {"megapixel", "megapixels"}:
        size = arguments.get("image_size")
        if isinstance(size, Mapping) and {"width", "height"} <= size.keys():
            width, height = int(size["width"]), int(size["height"])
        else:
            width, height = _IMAGE_SIZES.get(str(size), (1024, 1024))
        return max(1, math.ceil(width * height / 1_000_000))
    if price.unit in {"1000 characters", "1k characters"}:
        text = str(arguments.get("prompt") or arguments.get("text") or "")
        return max(1, math.ceil(len(text) / 1000))
    raise SpendCapExceeded(
        f"{endpoint_id} costs ${price.unit_price:g} per {price.unit!r}, which the spend cap "
        "cannot estimate before the request; remove the cap to use it"
    )


async def _unit_price(client: httpx.AsyncClient, endpoint_id: str) -> Price:
    try:
        response = await client.get(PRICING_URL, params={"endpoint_id": endpoint_id})
        response.raise_for_status()
        prices: Any = response.json().get("prices")
        entry = next(p for p in prices if p.get("endpoint_id") == endpoint_id)
        price = Price(float(entry["unit_price"]), str(entry.get("unit", "")).strip().lower())
        currency = str(entry.get("currency", "USD")).upper()
    except Exception as exc:  # noqa: BLE001 - any unreadable price refuses the request
        raise SpendCapExceeded(
            f"the fal spend cap is set but the price of {endpoint_id} could not be read: {exc}"
        ) from exc
    if currency != "USD":
        raise SpendCapExceeded(
            f"{endpoint_id} is priced in {currency}; the spend cap counts dollars"
        )
    return price
