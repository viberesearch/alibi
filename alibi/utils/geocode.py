"""Coordinates for a place given by name and address (Google Geocoding API).

A Google Maps share link often resolves to a place search (``?q=<name,
address>``) that carries no coordinates. With ``ALIBI_GEOCODE_ENABLED`` and
``ALIBI_MAPS_API_KEY`` set, the place text is geocoded instead. Off by
default: the call sends the place text to Google.

The point is evidence for the purchase it is stored on, never vendor
identity: a new business can open at the same address.
"""

from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)

_URL = "https://maps.googleapis.com/maps/api/geocode/json"


def geocode_place(
    text: str, api_key: str, *, timeout: float = 10.0
) -> dict[str, Any] | None:
    """Return ``{lat, lng, location_type, place_id, formatted_address}`` or None.

    None when the text is empty, the API finds nothing, or the call fails
    (logged, never raised: a location without coordinates is still stored).
    """
    text = (text or "").strip()
    if not text or not api_key:
        return None
    url = _URL + "?" + urllib.parse.urlencode({"address": text, "key": api_key})
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # nosec B310
            data = json.load(resp)
    except Exception as e:
        logger.warning("Geocoding failed: %s", type(e).__name__)
        return None
    status = data.get("status")
    if status != "OK":
        # REQUEST_DENIED etc. carry an error_message; it never contains the key.
        logger.warning(
            "Geocoding returned %s: %s", status, (data.get("error_message") or "")[:200]
        )
        return None
    result = (data.get("results") or [{}])[0]
    loc = (result.get("geometry") or {}).get("location") or {}
    try:
        lat, lng = float(loc["lat"]), float(loc["lng"])
    except KeyError, TypeError, ValueError:
        return None
    return {
        "lat": lat,
        "lng": lng,
        "location_type": (result.get("geometry") or {}).get("location_type"),
        "place_id": result.get("place_id"),
        "formatted_address": result.get("formatted_address"),
    }
