"""Booking tools: search bookable flights, book, view, and cancel (Duffel flight API).

Duffel's TEST mode is a real booking API with a sandbox airline: the whole flow works exactly like
production (offer -> order -> cancellation) but no real ticket is issued and no real money moves.
Real tickets need a LIVE Duffel account, which is blocked here unless ALLOW_LIVE_BOOKINGS=yes.

Safety rules built in:
  - book_flight_offer and confirm_order_cancellation are SENSITIVE: the graph pauses for human approval.
  - Cancelling is a two-step flow: get_cancellation_quote (free, shows the refund) then confirm.
  - Personal data (names, email, phone, date of birth) is never written to agent.log.
  - Ids are validated before they are placed in a URL.
"""

import json
import os
import re
import sqlite3
from contextlib import closing
from datetime import date, datetime
from pathlib import Path
from typing import Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

import tools
from tools import NotConfigured, _airport, _json, _redact, logged

DATA_PATH = Path("agent_data.db")  # local record of bookings + the saved traveller profile
DUFFEL_URL = "https://api.duffel.com"
DUFFEL_VERSION = "v2"
SEARCH_TIMEOUT = 60  # airline searches can be slow
MAX_OFFERS = 6
CABINS = {"economy", "premium_economy", "business", "first"}
SENSITIVE_TOOLS = {"book_flight_offer", "confirm_order_cancellation"}  # the graph asks the human first

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PHONE_RE = re.compile(r"^\+\d{7,15}$")
ID_RE = re.compile(r"^[A-Za-z0-9_\-]{5,80}$")


# ---------------------------------------------------------------------------
# Mode and Duffel HTTP client
# ---------------------------------------------------------------------------
def booking_mode() -> str:
    token = os.getenv("DUFFEL_API_TOKEN", "")
    if not token:
        return "not_configured"
    return "test" if token.startswith("duffel_test") else "live"


def mode_label() -> str:
    return {
        "test": "TEST MODE (Duffel sandbox: fictional airline and schedules, no real ticket, no real money)",
        "live": "LIVE token configured (real bookings are blocked unless ALLOW_LIVE_BOOKINGS=yes)",
        "not_configured": "NOT CONFIGURED (booking is disabled until DUFFEL_API_TOKEN is set)",
    }[booking_mode()]


def _require_bookable_mode() -> None:
    mode = booking_mode()
    if mode == "not_configured":
        raise NotConfigured(
            "booking needs DUFFEL_API_TOKEN (free test token at duffel.com -> Developers -> Access tokens). "
            "Tell the user booking is not set up; you can still research flights."
        )
    if mode == "live" and os.getenv("ALLOW_LIVE_BOOKINGS", "").lower() != "yes":
        raise ValueError(
            "a LIVE Duffel token is configured and real bookings are blocked by default. Use a TEST token "
            "(duffel_test_...) or set ALLOW_LIVE_BOOKINGS=yes only if you really intend to spend real money."
        )


def _duffel_error(resp) -> str:
    try:
        errors = resp.json().get("errors", [])
        message = "; ".join(e.get("message") or e.get("title", "") for e in errors) or resp.text[:200]
    except Exception:  # noqa: BLE001
        message = (resp.text or "")[:200]
    if resp.status_code == 401:
        message = "invalid or expired Duffel token. " + message
    elif resp.status_code == 429:
        message = "Duffel rate limit reached, try again shortly. " + message
    return f"Duffel error (HTTP {resp.status_code}): {message}"


def _duffel(method: str, path: str, body=None, params=None, timeout: int = tools.HTTP_TIMEOUT):
    token = os.getenv("DUFFEL_API_TOKEN")
    if not token:
        raise NotConfigured("booking needs DUFFEL_API_TOKEN (free test token at duffel.com). You can still research flights.")
    headers = {
        "Authorization": f"Bearer {token}", "Duffel-Version": DUFFEL_VERSION,
        "Accept": "application/json", "Content-Type": "application/json",
    }
    session = tools._session()
    url = DUFFEL_URL + path
    if method == "GET":
        resp = session.get(url, headers=headers, params=params, timeout=timeout)
    else:
        resp = session.post(url, headers=headers, params=params, json=body, timeout=timeout)
    if resp.status_code >= 400:
        raise ValueError(_duffel_error(resp))
    data = resp.json()
    return data.get("data", data)


def _check_id(value: str, what: str) -> str:
    value = (value or "").strip()
    if not ID_RE.fullmatch(value):
        raise ValueError(f"{what} '{value}' does not look like a valid id.")
    return value


# ---------------------------------------------------------------------------
# Local storage (bookings made by this agent + saved traveller profile)
# ---------------------------------------------------------------------------
def _db() -> sqlite3.Connection:
    conn = sqlite3.connect(DATA_PATH)
    conn.row_factory = sqlite3.Row
    conn.executescript(
        "CREATE TABLE IF NOT EXISTS bookings (order_id TEXT PRIMARY KEY, booking_reference TEXT, route TEXT, "
        "total TEXT, mode TEXT, status TEXT, passengers TEXT, created_at TEXT);"
        "CREATE TABLE IF NOT EXISTS profile (key TEXT PRIMARY KEY, data TEXT);"
    )
    return conn


def _save_booking(order_id, reference, route, total, mode, passengers) -> None:
    with closing(_db()) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO bookings VALUES (?,?,?,?,?,?,?,?)",
            (order_id, reference, route, total, mode, "CONFIRMED", passengers, datetime.now().isoformat(timespec="seconds")),
        )
        conn.commit()


def _set_booking_status(order_id: str, status: str) -> None:
    with closing(_db()) as conn:
        conn.execute("UPDATE bookings SET status = ? WHERE order_id = ?", (status, order_id))
        conn.commit()


# ---------------------------------------------------------------------------
# Traveller details
# ---------------------------------------------------------------------------
class Traveller(BaseModel):
    """One passenger. Names must match the passport / ID exactly."""

    title: Literal["mr", "mrs", "ms", "miss", "dr"]
    given_name: str
    family_name: str
    gender: Literal["m", "f"]
    born_on: str = Field(description="Date of birth, YYYY-MM-DD")
    email: str
    phone_number: str = Field(description="International format with country code, e.g. +919876543210")

    @field_validator("title", "gender", mode="before")
    @classmethod
    def _lower(cls, value):
        return value.strip().lower().rstrip(".") if isinstance(value, str) else value


def _as_dict(traveller) -> dict:
    return traveller.model_dump() if isinstance(traveller, BaseModel) else dict(traveller)


def _validate_traveller(data: dict, index: int = 0) -> dict:
    label = f"traveller {index + 1}"
    given, family = data["given_name"].strip(), data["family_name"].strip()
    if not given or not family:
        raise ValueError(f"{label}: first and last name are required.")
    try:
        born = date.fromisoformat(data["born_on"].strip())
    except ValueError:
        raise ValueError(f"{label}: born_on must be in YYYY-MM-DD format.") from None
    if born >= date.today():
        raise ValueError(f"{label}: born_on must be a date in the past.")
    email = data["email"].strip()
    if not EMAIL_RE.fullmatch(email):
        raise ValueError(f"{label}: email '{email}' is not valid.")
    phone = re.sub(r"[\s\-()]", "", data["phone_number"])
    if not PHONE_RE.fullmatch(phone):
        raise ValueError(f"{label}: phone number must include the country code, e.g. +919876543210.")
    return {
        "title": data["title"], "given_name": given, "family_name": family, "gender": data["gender"],
        "born_on": born.isoformat(), "email": email, "phone_number": phone,
    }


@tool
@logged
def save_traveller_profile(
    title: str, given_name: str, family_name: str, gender: str, born_on: str, email: str, phone_number: str
) -> str:
    """Save the main traveller's details on this computer so they need not be typed again for the next booking.
    Only call this AFTER the user agreed to save their details. title: mr/mrs/ms/miss/dr, gender: m or f,
    born_on: YYYY-MM-DD, phone_number with country code."""
    traveller = Traveller(
        title=title, given_name=given_name, family_name=family_name, gender=gender,
        born_on=born_on, email=email, phone_number=phone_number,
    )
    clean = _validate_traveller(_as_dict(traveller))
    with closing(_db()) as conn:
        conn.execute("INSERT OR REPLACE INTO profile VALUES ('default', ?)", (json.dumps(clean),))
        conn.commit()
    return f"Saved traveller profile for {clean['given_name']} {clean['family_name']} (stored locally only)."


@tool
@logged
def get_traveller_profile() -> str:
    """Return the saved traveller details (if the user saved them before), to pre-fill a booking."""
    with closing(_db()) as conn:
        row = conn.execute("SELECT data FROM profile WHERE key = 'default'").fetchone()
    return row["data"] if row else "No saved traveller profile. Ask the user for the passenger details."


# ---------------------------------------------------------------------------
# Offer / order summaries
# ---------------------------------------------------------------------------
def _summarize_slice(sl: dict) -> dict:
    segs = sl.get("segments", [])
    return {
        "from": segs[0]["origin"]["iata_code"], "to": segs[-1]["destination"]["iata_code"],
        "departs": segs[0]["departing_at"], "arrives": segs[-1]["arriving_at"],
        "flights": [f"{s['marketing_carrier']['iata_code']}{s['marketing_carrier_flight_number']}" for s in segs],
        "stops": len(segs) - 1, "duration": sl.get("duration"),
    }


def _summarize_offer(offer: dict) -> dict:
    return {
        "offer_id": offer["id"], "airline": offer.get("owner", {}).get("name"),
        "total": f"{offer['total_amount']} {offer['total_currency']}",
        "slices": [_summarize_slice(sl) for sl in offer.get("slices", []) if sl.get("segments")],
        "passengers": len(offer.get("passengers", [])), "expires_at": offer.get("expires_at"),
    }


# ---------------------------------------------------------------------------
# Tools: search and book
# ---------------------------------------------------------------------------
@tool
@logged
def search_bookable_flights(
    origin: str,
    destination: str,
    departure_date: str,
    return_date: Optional[str] = None,
    adults: int = 1,
    cabin_class: Optional[str] = None,
    max_connections: int = 1,
) -> str:
    """Search flights that can actually be BOOKED through the booking provider (returns offer ids).
    origin / destination: IATA codes. departure_date (and optional return_date): YYYY-MM-DD.
    adults: 1-9. cabin_class: economy, premium_economy, business or first. max_connections: 0 = nonstop only.
    In TEST mode the inventory is a sandbox (fictional airline and schedules), NOT real flights."""
    _require_bookable_mode()
    o, d = _airport(origin)["iata"], _airport(destination)["iata"]
    if o == d:
        raise ValueError("origin and destination are the same airport.")
    days = []
    for label, value in (("departure_date", departure_date), ("return_date", return_date)):
        if value is None:
            continue
        try:
            day = date.fromisoformat(value)
        except ValueError:
            raise ValueError(f"{label} must be in YYYY-MM-DD format.") from None
        if day < date.today():
            raise ValueError(f"{label} {value} is in the past (today is {date.today().isoformat()}).")
        days.append(day)
    if len(days) == 2 and days[1] < days[0]:
        raise ValueError("return_date is before departure_date.")
    if not 1 <= int(adults) <= 9:
        raise ValueError("adults must be between 1 and 9.")
    if cabin_class and cabin_class.lower() not in CABINS:
        raise ValueError(f"cabin_class must be one of {sorted(CABINS)}.")
    if not 0 <= int(max_connections) <= 2:
        raise ValueError("max_connections must be 0, 1 or 2.")

    slices = [{"origin": o, "destination": d, "departure_date": departure_date}]
    if return_date:
        slices.append({"origin": d, "destination": o, "departure_date": return_date})
    body = {"data": {"slices": slices, "passengers": [{"type": "adult"} for _ in range(int(adults))],
                     "max_connections": int(max_connections)}}
    if cabin_class:
        body["data"]["cabin_class"] = cabin_class.lower()
    data = _duffel("POST", "/air/offer_requests", body=body, params={"return_offers": "true"}, timeout=SEARCH_TIMEOUT)
    offers = sorted(data.get("offers", []), key=lambda off: float(off.get("total_amount", 1e12)))
    summaries = [_summarize_offer(off) for off in offers if off.get("slices")][:MAX_OFFERS]
    if not summaries:
        return f"No bookable offers for {o}->{d} on {departure_date}. Try another date or allow more connections."
    return _json({
        "mode": mode_label(), "adults": int(adults), "cheapest_first": summaries,
        "note": "Offers expire quickly. Use offer_id with book_flight_offer. Prices are per whole offer (all passengers).",
    })


@tool
@logged
def book_flight_offer(offer_id: str, travellers: list[Traveller]) -> str:
    """BOOK a flight offer for the given travellers (one entry per passenger of the offer, in the same
    order). This spends money (in TEST mode: sandbox money) so the user is asked to approve first.
    Before calling: the user chose this offer, you collected every traveller's details, and you showed
    the user a summary with the total price."""
    _require_bookable_mode()
    offer_id = _check_id(offer_id, "offer_id")
    people = [_validate_traveller(_as_dict(t), i) for i, t in enumerate(travellers)]
    offer = _duffel("GET", f"/air/offers/{offer_id}")  # fresh price + passenger ids (offers go stale)
    offer_pax = offer.get("passengers", [])
    if any(p.get("type", "adult") != "adult" for p in offer_pax):
        raise ValueError("only adult passengers are supported by this agent.")
    if len(offer_pax) != len(people):
        raise ValueError(f"this offer is for {len(offer_pax)} passenger(s) but {len(people)} traveller(s) were given.")
    body = {"data": {
        "type": "instant",
        "selected_offers": [offer["id"]],
        "payments": [{"type": "balance", "currency": offer["total_currency"], "amount": offer["total_amount"]}],
        "passengers": [{"id": pax["id"], **person} for pax, person in zip(offer_pax, people)],
    }}
    order = _duffel("POST", "/air/orders", body=body)
    slices = [_summarize_slice(sl) for sl in order.get("slices", []) if sl.get("segments")]
    route = " | ".join(f"{s['from']}->{s['to']} {s['departs'][:16]} {','.join(s['flights'])}" for s in slices)
    total = f"{order.get('total_amount')} {order.get('total_currency')}"
    names = ", ".join(f"{p['given_name']} {p['family_name']}" for p in people)
    _save_booking(order["id"], order.get("booking_reference"), route, total, booking_mode(), names)
    return _json({
        "result": "BOOKED", "mode": mode_label(), "order_id": order["id"],
        "booking_reference": order.get("booking_reference"), "total": total, "itinerary": slices, "travellers": names,
        "note": "Keep the order_id: it is needed to view or cancel this booking.",
    })


# ---------------------------------------------------------------------------
# Tools: view and cancel
# ---------------------------------------------------------------------------
@tool
@logged
def list_my_bookings() -> str:
    """List the bookings made through this agent (order id, reference, route, price, status)."""
    with closing(_db()) as conn:
        rows = [dict(r) for r in conn.execute("SELECT * FROM bookings ORDER BY created_at DESC").fetchall()]
    return _json(rows) if rows else "No bookings have been made through this agent yet."


@tool
@logged
def get_booking_details(order_id: str) -> str:
    """Fetch the current details of a booking from the booking provider: itinerary, passengers,
    price and whether it can be cancelled."""
    _require_bookable_mode()
    order = _duffel("GET", f"/air/orders/{_check_id(order_id, 'order_id')}")
    return _json({
        "order_id": order.get("id"), "booking_reference": order.get("booking_reference"),
        "total": f"{order.get('total_amount')} {order.get('total_currency')}",
        "itinerary": [_summarize_slice(sl) for sl in order.get("slices", []) if sl.get("segments")],
        "passengers": [f"{p.get('given_name', '')} {p.get('family_name', '')}".strip() for p in order.get("passengers", [])],
        "can_cancel": "cancel" in (order.get("available_actions") or []),
        "cancelled_at": (order.get("cancellation") or {}).get("confirmed_at"),
        "mode": mode_label(),
    })


@tool
@logged
def get_cancellation_quote(order_id: str) -> str:
    """Ask what a cancellation would refund. This does NOT cancel anything. Show the refund to the user
    and only call confirm_order_cancellation if they agree."""
    _require_bookable_mode()
    order_id = _check_id(order_id, "order_id")
    order = _duffel("GET", f"/air/orders/{order_id}")
    if "cancel" not in (order.get("available_actions") or []):
        raise ValueError("this order cannot be cancelled through the API (airline rules or it is already cancelled).")
    quote = _duffel("POST", "/air/order_cancellations", body={"data": {"order_id": order_id}})
    return _json({
        "cancellation_id": quote.get("id"), "order_id": order_id,
        "refund": f"{quote.get('refund_amount')} {quote.get('refund_currency')}",
        "refund_to": quote.get("refund_to"), "quote_expires_at": quote.get("expires_at"),
        "status": "QUOTE ONLY: nothing is cancelled yet. Confirm with confirm_order_cancellation after the user agrees.",
    })


@tool
@logged
def confirm_order_cancellation(cancellation_id: str) -> str:
    """CONFIRM a cancellation using the cancellation_id from get_cancellation_quote. This is final, so the
    user is asked to approve first. Only call it after the user saw the refund amount and agreed."""
    _require_bookable_mode()
    result = _duffel("POST", f"/air/order_cancellations/{_check_id(cancellation_id, 'cancellation_id')}/actions/confirm")
    if result.get("order_id"):
        _set_booking_status(result["order_id"], "CANCELLED")
    return _json({
        "result": "CANCELLED", "order_id": result.get("order_id"), "confirmed_at": result.get("confirmed_at"),
        "refund": f"{result.get('refund_amount')} {result.get('refund_currency')}", "refund_to": result.get("refund_to"),
        "mode": mode_label(),
    })


BOOKING_TOOLS = [
    search_bookable_flights, book_flight_offer, list_my_bookings, get_booking_details,
    get_cancellation_quote, confirm_order_cancellation, get_traveller_profile, save_traveller_profile,
]


# ---------------------------------------------------------------------------
# Approval preview (shown to the human before a sensitive action runs)
# ---------------------------------------------------------------------------
def describe_action(call: dict) -> list:
    """Human-readable lines about what a pending sensitive tool call will do."""
    name, args = call["name"], call.get("args", {})
    try:
        if name == "book_flight_offer":
            info = _summarize_offer(_duffel("GET", f"/air/offers/{_check_id(args.get('offer_id', ''), 'offer_id')}"))
            lines = [f"Book with {info['airline']} for a total of {info['total']}"]
            lines += [f"  {s['from']} -> {s['to']}  departs {s['departs']}  flights {', '.join(s['flights'])}" for s in info["slices"]]
            people = ", ".join(f"{t.get('given_name', '')} {t.get('family_name', '')}" for t in args.get("travellers", []))
            return lines + [f"  Travellers: {people}", f"  {mode_label()}"]
        if name == "confirm_order_cancellation":
            quote = _duffel("GET", f"/air/order_cancellations/{_check_id(args.get('cancellation_id', ''), 'cancellation_id')}")
            return [f"Cancel order {quote.get('order_id')} permanently. Refund: {quote.get('refund_amount')} {quote.get('refund_currency')} to {quote.get('refund_to')}"]
    except Exception as exc:  # noqa: BLE001
        return [f"(could not load details: {_redact(str(exc))})"]
    return []