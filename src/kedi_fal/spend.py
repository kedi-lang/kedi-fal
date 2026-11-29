"""An optional cap on what this process spends on fal.

fal's client has no spending limit; the account's only hard limit is its credit balance. Set
``KEDI_FAL_MAX_SPEND_USD`` (or call ``set_spend_cap``) and each request first reads its endpoint's
unit price, adds it to the running total and is refused, before submission, when the total would
pass the cap. The cap fails closed: a price that cannot be read, or one charged per a unit other
than the request or the image (per megapixel or second, say), refuses the request.
"""

from __future__ import annotations

import os
import threading
from typing import Any

import httpx

PRICING_URL = "https://api.fal.ai/v1/models/pricing"
_PER_REQUEST_UNITS = frozenset({"image", "images", "request", "requests", "call", "calls"})

_cap: float | None = None
_spent = 0.0
_prices: dict[str, float] = {}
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


async def reserve(client: httpx.AsyncClient, endpoint_id: str) -> float:
    """Add one request to ``endpoint_id`` to the total, or refuse it; return the amount added."""

    global _spent
    cap = _active_cap()
    if cap is None:
        return 0.0
    price = _prices.get(endpoint_id)
    if price is None:
        price = _prices[endpoint_id] = await _unit_price(client, endpoint_id)
    with _lock:
        if _spent + price > cap:
            raise SpendCapExceeded(
                f"a request to {endpoint_id} (${price:g}) would bring this process's fal "
                f"spending to ${_spent + price:g}, past the ${cap:g} cap"
            )
        _spent += price
    return price


def refund(amount: float) -> None:
    """Take back a reservation for a request fal refused before running it."""

    global _spent
    with _lock:
        _spent = max(0.0, _spent - amount)


async def _unit_price(client: httpx.AsyncClient, endpoint_id: str) -> float:
    try:
        response = await client.get(PRICING_URL, params={"endpoint_id": endpoint_id})
        response.raise_for_status()
        prices: Any = response.json().get("prices")
        entry = next(p for p in prices if p.get("endpoint_id") == endpoint_id)
        unit = str(entry.get("unit", "")).lower()
        price = float(entry["unit_price"])
        currency = str(entry.get("currency", "USD")).upper()
    except Exception as exc:  # noqa: BLE001 - any unreadable price refuses the request
        raise SpendCapExceeded(
            f"the fal spend cap is set but the price of {endpoint_id} could not be read: {exc}"
        ) from exc
    if unit not in _PER_REQUEST_UNITS or currency != "USD":
        raise SpendCapExceeded(
            f"{endpoint_id} costs {price:g} {currency} per {unit!r}, which the spend cap cannot "
            "count per request; remove the cap to use it"
        )
    return price
