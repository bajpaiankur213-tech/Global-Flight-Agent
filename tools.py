"""Tools for the global flight research agent.

Layers (each one degrades gracefully when its API key is missing):
  1. Offline reference data : find_airport, route_facts        (no key, no internet)
  2. Live fares             : search_flight_fares              (Ignav API, IGNAV_API_KEY)
  3. Live flight tracking   : track_flight_live, aircraft_near_airport, airport_traffic (OpenSky, free)
  4. Web research           : search_web, read_webpage         (Tavily if TAVILY_API_KEY, else DuckDuckGo)

Every tool returns a plain string. Failures are returned as "Error: ..." / "NOT_CONFIGURED: ..."
(never raised), so the agent can read the problem and choose another route.
"""

import csv
import io
import ipaddress
import json
import logging
import os
import re
import socket
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from functools import lru_cache, wraps
from math import asin, cos, radians, sin, sqrt
from typing import Optional
from urllib.parse import urljoin, urlparse
from zoneinfo import ZoneInfo

import requests
from langchain_core.tools import tool
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger("flight_agent")

HTTP_TIMEOUT = 20  # seconds
USER_AGENT = "flight-research-agent/1.0"
FARE_CACHE_SECONDS = 600
STATUS_CACHE_SECONDS = 60
WEB_CACHE_SECONDS = 900
MAX_PAGE_CHARS = 3000  # per read_webpage call (keeps LLM token usage low)
MAX_FARE_RESULTS = 6
MAX_FARE_DAYS_AHEAD = 330

IGNAV_URL = "https://ignav.com/api/fares/one-way"
OPENSKY_API = "https://opensky-network.org/api"
OPENSKY_TOKEN_URL = "https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token"
OPENFLIGHTS_AIRLINES_URL = "https://raw.githubusercontent.com/jpatokal/openflights/master/data/airlines.dat"
AIRLINES_CACHE = Path(".flight_cache")
AIRLINES_MAX_AGE_DAYS = 7

SECRET_ENV_VARS = ("GROQ_API_KEY", "IGNAV_API_KEY", "OPENSKY_CLIENT_ID", "OPENSKY_CLIENT_SECRET", "TAVILY_API_KEY", "DUFFEL_API_TOKEN")

# tools whose arguments contain personal data: their arguments are never written to the log
PII_TOOLS = {"book_flight_offer", "save_traveller_profile"}


class NotConfigured(Exception):
    """A capability needs an API key that is not set. The message tells the agent what to do instead."""


# ---------------------------------------------------------------------------
# Plumbing: secrets redaction, logging, caching, HTTP session
# ---------------------------------------------------------------------------
def _redact(text: str) -> str:
    """Remove API keys from any text (error messages can contain request URLs)."""
    for name in SECRET_ENV_VARS:
        secret = os.getenv(name)
        if secret and len(secret) > 5:
            text = text.replace(secret, "***")
    return text


def logged(fn):
    """Log every tool call (name, args, duration, status) and never let an exception escape."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        start = time.time()
        try:
            result = fn(*args, **kwargs)
            status = "error" if result.startswith(("Error", "NOT_CONFIGURED")) else "ok"
        except NotConfigured as exc:
            result, status = f"NOT_CONFIGURED: {_redact(str(exc))}", "error"
        except ValueError as exc:  # bad input from the model: explain it
            result, status = f"Error: {_redact(str(exc))}", "invalid_input"
        except Exception as exc:  # noqa: BLE001  (network problems, parsing, ...)
            result, status = f"Error: {_redact(f'{type(exc).__name__}: {exc}')}", "exception"
        logger.info(
            "tool=%s status=%s ms=%d args=%s",
            fn.__name__, status, (time.time() - start) * 1000,
            "[hidden: personal data]" if fn.__name__ in PII_TOOLS else _redact(str(kwargs or args))[:300],
        )
        return result

    return wrapper


_CACHE: dict = {}


def ttl_cache(seconds: int):
    """Cache successful string results for `seconds` (saves API credits and tokens)."""

    def decorator(fn):
        @wraps(fn)
        def wrapper(*args):
            key = (fn.__name__, args)
            hit = _CACHE.get(key)
            if hit and time.time() - hit[0] < seconds:
                return hit[1]
            value = fn(*args)
            if not value.startswith(("Error", "NOT_CONFIGURED")):
                _CACHE[key] = (time.time(), value)
            return value

        return wrapper

    return decorator


@lru_cache(maxsize=1)
def _session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=2, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "POST"}), raise_on_status=False,
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.mount("http://", HTTPAdapter(max_retries=retry))
    session.headers.update({"User-Agent": USER_AGENT})
    return session


def _check_response(resp, service: str) -> None:
    if resp.status_code in (401, 403):
        raise ValueError(f"{service} rejected the API key (HTTP {resp.status_code}). Check the key in .env.")
    if resp.status_code == 429:
        raise ValueError(f"{service} rate limit or free credits exhausted (HTTP 429). Try later or use search_web.")
    if resp.status_code >= 400:
        raise ValueError(f"{service} returned HTTP {resp.status_code}: {resp.text[:200]}")


def _json(data) -> str:
    return json.dumps(data, ensure_ascii=False, default=str, separators=(",", ":"))  # compact = fewer LLM tokens


# ---------------------------------------------------------------------------
# 1. Offline reference data
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _airports() -> dict:
    import airportsdata  # ~8000 airports worldwide, bundled offline

    return airportsdata.load("IATA")


def _airport(code: str) -> dict:
    code = (code or "").strip().upper()
    airport = _airports().get(code) if re.fullmatch(r"[A-Z]{3}", code) else None
    if not airport:
        raise ValueError(f"'{code}' is not a known 3-letter IATA airport code. Use find_airport to look it up.")
    return airport


def _airport_row(a: dict) -> dict:
    return {
        "iata": a["iata"], "name": a["name"], "city": a["city"],
        "region": a.get("subd", ""), "country": a["country"], "timezone": a["tz"],
    }


@tool
@logged
def find_airport(query: str) -> str:
    """Find airports worldwide by IATA code, city, state/region or airport name (offline data).
    Use it to turn a place name into airport codes before searching fares. Returns up to 8 matches;
    big cities have several airports (e.g. London: LHR, LGW, STN, LTN, LCY)."""
    q = query.strip()
    if not q:
        raise ValueError("query is empty.")
    data = _airports()
    if len(q) == 3 and q.upper() in data:
        return _json([_airport_row(data[q.upper()])])
    ql = q.lower()
    scored = []
    for airport in data.values():
        city, region, name = airport["city"].lower(), airport.get("subd", "").lower(), airport["name"].lower()
        if ql == city:
            score = 0
        elif ql == region:
            score = 1
        elif city.startswith(ql):
            score = 2
        elif ql in name:
            score = 3
        elif ql in city or ql in region:
            score = 4
        else:
            continue
        scored.append((score, 0 if "international" in name else 1, name, airport))
    scored.sort(key=lambda item: item[:3])
    if not scored:
        return f"No airport found for '{query}'. Try another spelling or use search_web."
    return _json([_airport_row(item[3]) for item in scored[:8]])


def _haversine_km(a: dict, b: dict) -> float:
    lat1, lon1, lat2, lon2 = map(radians, (a["lat"], a["lon"], b["lat"], b["lon"]))
    h = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * asin(sqrt(h))


@tool
@logged
def route_facts(origin: str, destination: str) -> str:
    """Offline facts for an airport pair (IATA codes, e.g. DEL and LHR): great-circle distance,
    a rough nonstop flight-time ESTIMATE, and the time-zone difference. Not a schedule."""
    a, b = _airport(origin), _airport(destination)
    km = _haversine_km(a, b)
    minutes = round((km / 800 + 0.5) * 60)  # cruise ~800 km/h + 30 min for taxi/climb/descent
    now = datetime.now(ZoneInfo("UTC"))
    offset_a = now.astimezone(ZoneInfo(a["tz"])).utcoffset().total_seconds() / 3600
    offset_b = now.astimezone(ZoneInfo(b["tz"])).utcoffset().total_seconds() / 3600
    return _json({
        "origin": _airport_row(a), "destination": _airport_row(b),
        "distance_km": round(km), "distance_miles": round(km * 0.621371),
        "estimated_nonstop_time": f"{minutes // 60}h {minutes % 60}m (estimate only, not from a schedule)",
        "time_difference_hours": round(offset_b - offset_a, 2),
        "source": "offline airport dataset + great-circle calculation",
    })


# ---------------------------------------------------------------------------
# 2. Live fares (Ignav)
# ---------------------------------------------------------------------------
def _summarize_itinerary(itinerary: dict) -> Optional[dict]:
    outbound = itinerary.get("outbound", {})
    segments = outbound.get("segments", [])
    if not segments:
        return None
    price = itinerary.get("price", {})
    return {
        "price": f"{price.get('amount')} {price.get('currency')}",
        "price_amount": price.get("amount") if isinstance(price.get("amount"), (int, float)) else 10**9,
        "price_status": price.get("status"),
        "airline": outbound.get("carrier"),
        "flights": [f"{s.get('marketing_carrier_code', '')}{s.get('flight_number', '')}" for s in segments],
        "departs": f"{segments[0].get('departure_airport')} {segments[0].get('departure_time_local')}",
        "arrives": f"{segments[-1].get('arrival_airport')} {segments[-1].get('arrival_time_local')}",
        "duration_minutes": outbound.get("duration_minutes"),
        "stops": len(segments) - 1,
        "via": [s.get("arrival_airport") for s in segments[:-1]],
        "cabin": itinerary.get("cabin_class"),
    }


@ttl_cache(FARE_CACHE_SECONDS)
def _fetch_fares(origin: str, destination: str, departure_date: str, cabin_class, max_stops, market) -> str:
    key = os.getenv("IGNAV_API_KEY")
    if not key:
        return (
            "NOT_CONFIGURED: live fare search needs IGNAV_API_KEY (free key at ignav.com). "
            "Use search_web for approximate prices and tell the user they are NOT verified live fares."
        )
    body = {"origin": origin, "destination": destination, "departure_date": departure_date}
    if cabin_class:
        body["cabin_class"] = cabin_class.lower()
    if max_stops is not None:
        body["max_stops"] = max_stops
    if market:
        body["market"] = market.upper()
    resp = _session().post(IGNAV_URL, json=body, headers={"X-Api-Key": key}, timeout=HTTP_TIMEOUT)
    _check_response(resp, "Fare API (Ignav)")
    data = resp.json()
    results = [s for s in (_summarize_itinerary(i) for i in data.get("itineraries", [])) if s]
    if not results:
        return f"No fares found for {origin}->{destination} on {departure_date}."
    results.sort(key=lambda r: r["price_amount"])
    for r in results:
        r.pop("price_amount")
    return _json({
        "source": "Ignav fare search", "observed_at": data.get("observed_at"),
        "route": f"{origin}->{destination}", "date": departure_date, "one_way": True,
        "note": "Fares change quickly. Booking links are not included; book on the airline's website.",
        "cheapest_first": results[:MAX_FARE_RESULTS],
    })


@tool
@logged
def search_flight_fares(
    origin: str,
    destination: str,
    departure_date: str,
    cabin_class: Optional[str] = None,
    max_stops: Optional[int] = None,
    market: Optional[str] = None,
) -> str:
    """Search LIVE one-way flight fares between two airports anywhere in the world.
    origin / destination: 3-letter IATA codes (use find_airport first if you only have city names).
    departure_date: YYYY-MM-DD. cabin_class (optional): economy, premium_economy, business, first.
    max_stops (optional): 0 = nonstop only. market (optional): 2-letter country code that sets the currency
    (e.g. IN, US, GB). For a return trip call this tool twice (outbound and return).
    Returns the cheapest itineraries with airline, flight numbers, times, duration, stops and price."""
    o, d = _airport(origin)["iata"], _airport(destination)["iata"]
    if o == d:
        raise ValueError("origin and destination are the same airport.")
    try:
        day = date.fromisoformat(departure_date)
    except ValueError:
        raise ValueError("departure_date must be in YYYY-MM-DD format.") from None
    if day < date.today():
        raise ValueError(f"departure_date {departure_date} is in the past (today is {date.today().isoformat()}).")
    if day > date.today() + timedelta(days=MAX_FARE_DAYS_AHEAD):
        raise ValueError(f"fares are only available up to about {MAX_FARE_DAYS_AHEAD} days ahead.")
    return _fetch_fares(o, d, departure_date, cabin_class, max_stops, market)


# ---------------------------------------------------------------------------
# 3. Live flight tracking (OpenSky Network, free)
# ---------------------------------------------------------------------------
# OpenSky receives the ADS-B signals that aircraft broadcast. It knows WHERE a plane is right now, but it has
# no schedules, delays or gates. Airline names come from the OpenFlights list (downloaded once, cached on disk).
FALLBACK_AIRLINES = {  # IATA code -> (ICAO code, name); used if the OpenFlights list cannot be downloaded
    "AI": ("AIC", "Air India"), "6E": ("IGO", "IndiGo"), "SG": ("SEJ", "SpiceJet"), "IX": ("AXB", "Air India Express"),
    "QP": ("AKJ", "Akasa Air"), "EK": ("UAE", "Emirates"), "QR": ("QTR", "Qatar Airways"), "EY": ("ETD", "Etihad Airways"),
    "SQ": ("SIA", "Singapore Airlines"), "BA": ("BAW", "British Airways"), "LH": ("DLH", "Lufthansa"),
    "AF": ("AFR", "Air France"), "KL": ("KLM", "KLM"), "TK": ("THY", "Turkish Airlines"), "DL": ("DAL", "Delta Air Lines"),
    "AA": ("AAL", "American Airlines"), "UA": ("UAL", "United Airlines"), "AC": ("ACA", "Air Canada"),
    "QF": ("QFA", "Qantas"), "CX": ("CPA", "Cathay Pacific"), "JL": ("JAL", "Japan Airlines"),
    "NH": ("ANA", "All Nippon Airways"), "FR": ("RYR", "Ryanair"), "U2": ("EZY", "easyJet"), "VS": ("VIR", "Virgin Atlantic"),
}

STATE_FIELDS = [
    "icao24", "callsign", "origin_country", "time_position", "last_contact", "longitude", "latitude",
    "baro_altitude", "on_ground", "velocity", "true_track", "vertical_rate", "sensors", "geo_altitude",
    "squawk", "spi", "position_source",
]
_TOKEN = {"value": None, "expires": 0.0}
MAX_LIST_ROWS = 10  # keep tool results small: Groq free tier allows only ~8000 tokens per minute


def _parse_airlines(text: str) -> tuple:
    """Parse OpenFlights airlines.dat -> ({IATA: ICAO}, {ICAO: name}) for active airlines."""
    by_iata, names = {}, {}
    for row in csv.reader(io.StringIO(text)):
        if len(row) < 8:
            continue
        _id, name, _alias, iata, icao, _callsign, _country, active = row[:8]
        if active != "Y" or len(icao) != 3 or icao == "\\N":
            continue
        names.setdefault(icao.upper(), name)
        if len(iata) == 2 and iata != "\\N":
            by_iata.setdefault(iata.upper(), icao.upper())
    return by_iata, names


@lru_cache(maxsize=1)
def _airlines() -> tuple:
    """({IATA: ICAO}, {ICAO: name}). Built-in major airlines always work, even fully offline."""
    by_iata, names = {}, {}
    path = AIRLINES_CACHE / "airlines.dat"
    try:
        if not path.exists() or time.time() - path.stat().st_mtime > AIRLINES_MAX_AGE_DAYS * 86400:
            resp = _session().get(OPENFLIGHTS_AIRLINES_URL, timeout=60)
            if resp.status_code == 200 and resp.text:
                AIRLINES_CACHE.mkdir(exist_ok=True)
                path.write_text(resp.text, encoding="utf-8")
        if path.exists():
            by_iata, names = _parse_airlines(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        logger.warning("airline list unavailable, using the built-in list: %s", _redact(str(exc)))
    for iata, (icao, name) in FALLBACK_AIRLINES.items():
        by_iata[iata] = icao
        names.setdefault(icao, name)
    return by_iata, names


@lru_cache(maxsize=1)
def _airports_by_icao() -> dict:
    return {a["icao"]: a for a in _airports().values() if a.get("icao")}


def _airport_label(icao: Optional[str]) -> Optional[str]:
    if not icao:
        return None
    airport = _airports_by_icao().get(icao)
    return f"{airport['name']} ({airport['iata']})" if airport else icao


def _nearest_airport(lat: float, lon: float, max_km: float = 150) -> Optional[str]:
    point = {"lat": lat, "lon": lon}
    best = min(((_haversine_km(point, a), a) for a in _airports().values()), key=lambda item: item[0])
    return f"{best[1]['name']} ({best[1]['iata']}), {round(best[0])} km away" if best[0] <= max_km else None


def _opensky_headers() -> dict:
    """Anonymous by default; with OPENSKY_CLIENT_ID/SECRET it logs in (OAuth2) for more credits and history."""
    client_id, secret = os.getenv("OPENSKY_CLIENT_ID"), os.getenv("OPENSKY_CLIENT_SECRET")
    if not (client_id and secret):
        return {}
    if time.time() > _TOKEN["expires"] - 60:
        resp = _session().post(
            OPENSKY_TOKEN_URL,
            data={"grant_type": "client_credentials", "client_id": client_id, "client_secret": secret},
            timeout=HTTP_TIMEOUT,
        )
        if resp.status_code >= 400:
            raise ValueError(f"OpenSky login failed (HTTP {resp.status_code}). Check OPENSKY_CLIENT_ID and OPENSKY_CLIENT_SECRET.")
        data = resp.json()
        _TOKEN.update(value=data["access_token"], expires=time.time() + data.get("expires_in", 1800))
    return {"Authorization": f"Bearer {_TOKEN['value']}"}


def _opensky(path: str, **params):
    resp = _session().get(f"{OPENSKY_API}{path}", params=params, headers=_opensky_headers(), timeout=60)
    if resp.status_code == 404:
        return None  # OpenSky answers 404 when there is simply no data
    if resp.status_code in (401, 403):
        raise ValueError(
            f"OpenSky refused this request (HTTP {resp.status_code}). This data needs a free OpenSky account: "
            "set OPENSKY_CLIENT_ID and OPENSKY_CLIENT_SECRET in .env (opensky-network.org -> Account -> API client)."
        )
    if resp.status_code == 429:
        wait = resp.headers.get("X-Rate-Limit-Retry-After-Seconds", "unknown")
        raise ValueError(f"OpenSky free credits are used up (HTTP 429). Retry after about {wait} seconds, or log in with an account.")
    if resp.status_code >= 400:
        raise ValueError(f"OpenSky returned HTTP {resp.status_code}: {resp.text[:200]}")
    return resp.json()


def _summarize_state(raw: list, now: float) -> dict:
    s = dict(zip(STATE_FIELDS, raw))
    callsign = (s.get("callsign") or "").strip()
    altitude = s.get("geo_altitude") if s.get("geo_altitude") is not None else s.get("baro_altitude")
    summary = {
        "callsign": callsign,
        "airline": _airlines()[1].get(callsign[:3].upper()),
        "icao24": s.get("icao24"),
        "registered_country": s.get("origin_country"),  # where the aircraft is registered, NOT where the flight started
        "on_ground": s.get("on_ground"),
        "latitude": s.get("latitude"),
        "longitude": s.get("longitude"),
        "altitude_m": round(altitude) if altitude is not None else None,
        "altitude_ft": round(altitude * 3.28084) if altitude is not None else None,
        "speed_kmh": round(s["velocity"] * 3.6) if s.get("velocity") is not None else None,
        "heading_deg": round(s["true_track"]) if s.get("true_track") is not None else None,
        "vertical_rate_m_s": s.get("vertical_rate"),
        "seconds_since_last_signal": round(now - s["last_contact"]) if s.get("last_contact") else None,
    }
    if summary["latitude"] is not None and summary["longitude"] is not None:
        summary["nearest_airport"] = _nearest_airport(summary["latitude"], summary["longitude"])
    return {k: v for k, v in summary.items() if v is not None}


@ttl_cache(STATUS_CACHE_SECONDS)
def _fetch_live_flight(callsign: str) -> str:
    data = _opensky("/states/all") or {}  # worldwide snapshot; filtered here by callsign
    now = data.get("time") or time.time()
    matches = [s for s in data.get("states") or [] if s and (s[1] or "").strip().upper() == callsign]
    if not matches:
        return (
            f"No live signal for {callsign}. The flight may not be in the air right now, may be outside ADS-B "
            "coverage, or may use a different callsign than its flight number. This tool has no schedule data."
        )
    return _json({
        "source": "OpenSky Network (live ADS-B)", "observed_at": datetime.fromtimestamp(now, ZoneInfo("UTC")).isoformat(),
        "callsign_searched": callsign, "aircraft": [_summarize_state(s, now) for s in matches[:3]],
        "note": "Live position only: no schedule, delay or gate information. registered_country is the aircraft's registration, not the route.",
    })


@tool
@logged
def track_flight_live(flight_number: str) -> str:
    """Is this flight in the air right now, and where? Give an IATA flight number (AI101, EK202, BA117) or
    an ICAO callsign (AIC101). Returns the live position, altitude, speed, heading and the nearest airport.
    LIVE position only: there is no schedule, delay, gate or arrival-time data, and nothing for flights that
    are not flying at this moment."""
    code = re.sub(r"\s+", "", flight_number or "").upper()
    icao_match = re.fullmatch(r"([A-Z]{3})(\d{1,4}[A-Z]?)", code)
    iata_match = re.fullmatch(r"([A-Z0-9]{2})(\d{1,4}[A-Z]?)", code)
    if icao_match:
        callsign = code
    elif iata_match:
        icao = _airlines()[0].get(iata_match.group(1))
        if not icao:
            raise ValueError(f"unknown airline code '{iata_match.group(1)}'. Try the ICAO callsign instead (for example AIC101).")
        callsign = icao + iata_match.group(2)
    else:
        raise ValueError("flight_number must look like 'AI101' (airline code + number) or 'AIC101' (callsign).")
    return _fetch_live_flight(callsign)


@ttl_cache(STATUS_CACHE_SECONDS)
def _fetch_near_airport(iata: str, radius_km: int) -> str:
    airport = _airport(iata)
    dlat = radius_km / 111.0
    dlon = radius_km / (111.0 * max(cos(radians(airport["lat"])), 0.01))
    data = _opensky(
        "/states/all", lamin=airport["lat"] - dlat, lamax=airport["lat"] + dlat,
        lomin=airport["lon"] - dlon, lomax=airport["lon"] + dlon,
    ) or {}
    now = data.get("time") or time.time()
    rows = [_summarize_state(s, now) for s in data.get("states") or [] if s]
    for row in rows:
        row.pop("nearest_airport", None)
        row.pop("registered_country", None)
    rows.sort(key=lambda r: (not r.get("callsign"), r.get("on_ground") is True, r.get("altitude_m") or 0))
    if not rows:
        return f"No aircraft within {radius_km} km of {airport['name']} right now."
    return _json({
        "source": "OpenSky Network (live ADS-B)", "airport": _airport_row(airport), "radius_km": radius_km,
        "aircraft_in_range": len(rows), "showing": min(len(rows), MAX_LIST_ROWS), "aircraft": rows[:MAX_LIST_ROWS],
        "note": "Live positions only. Planes without a callsign are usually private or military aircraft.",
    })


@tool
@logged
def aircraft_near_airport(airport: str, radius_km: int = 50) -> str:
    """List the aircraft currently flying within radius_km (5-200) of an airport (IATA code, e.g. BLR),
    with callsign, airline, altitude, speed and whether they are on the ground. Live data only."""
    iata = _airport(airport)["iata"]
    return _fetch_near_airport(iata, max(5, min(int(radius_km), 200)))


@ttl_cache(300)
def _fetch_airport_traffic(iata: str, kind: str, hours: int) -> str:
    airport = _airport(iata)
    if not airport.get("icao"):
        raise ValueError(f"{iata} has no ICAO code in the dataset, so OpenSky cannot be queried for it.")
    end = int(time.time())
    rows = _opensky(f"/flights/{kind}", airport=airport["icao"], begin=end - hours * 3600, end=end) or []
    if not rows:
        return (
            f"No {kind}s found at {airport['name']} in the last {hours} h. OpenSky fills these lists in batches, "
            "so the most recent hours are often missing. Try a longer window (up to 48 h)."
        )
    names = _airlines()[1]
    flights = []
    for row in sorted(rows, key=lambda r: r.get("lastSeen") or 0, reverse=True):
        callsign = (row.get("callsign") or "").strip()
        flights.append({
            "callsign": callsign, "airline": names.get(callsign[:3].upper()),
            "from": _airport_label(row.get("estDepartureAirport")), "to": _airport_label(row.get("estArrivalAirport")),
            "last_seen_utc": datetime.fromtimestamp(row["lastSeen"], ZoneInfo("UTC")).strftime("%Y-%m-%d %H:%M") if row.get("lastSeen") else None,
        })
        flights[-1] = {k: v for k, v in flights[-1].items() if v is not None}
    return _json({
        "source": "OpenSky Network", "airport": airport["iata"], "direction": kind + "s", "window_hours": hours,
        "total": len(flights), "showing": min(len(flights), MAX_LIST_ROWS), "flights": flights[:MAX_LIST_ROWS],
        "note": "Times are UTC estimates from received signals, not scheduled times. Recent hours may be incomplete.",
    })


@tool
@logged
def airport_traffic(airport: str, direction: str = "arrivals", hours: int = 24) -> str:
    """Recent real flights at an airport (IATA code, e.g. DEL): 'arrivals' or 'departures' during the last
    `hours` (1-48), newest first, with callsign, airline, and where they came from or went to.
    Observed traffic from OpenSky (needs a free OpenSky account in .env), not the published schedule."""
    direction = (direction or "").strip().lower()
    if direction not in ("arrivals", "departures"):
        raise ValueError("direction must be 'arrivals' or 'departures'.")
    iata = _airport(airport)["iata"]
    return _fetch_airport_traffic(iata, direction[:-1], max(1, min(int(hours), 48)))


# ---------------------------------------------------------------------------
# 4. Web research
# ---------------------------------------------------------------------------
@ttl_cache(WEB_CACHE_SECONDS)
def _web_search(query: str, max_results: int) -> str:
    if os.getenv("TAVILY_API_KEY"):
        from tavily import TavilyClient

        response = TavilyClient(api_key=os.environ["TAVILY_API_KEY"]).search(query, max_results=max_results)
        rows = [(r.get("title", ""), r.get("url", ""), r.get("content", "")) for r in response.get("results", [])]
        engine = "Tavily"
    else:
        from ddgs import DDGS

        rows = [(r.get("title", ""), r.get("href", ""), r.get("body", "")) for r in DDGS().text(query, max_results=max_results)]
        engine = "DuckDuckGo"
    if not rows:
        return "No web results found. Try different keywords."
    return _json({
        "engine": engine,
        "results": [{"title": t, "url": u, "snippet": s[:300]} for t, u, s in rows],
        "note": "Snippets are short. Use read_webpage on the best official page before quoting fees, limits or rules.",
    })


@tool
@logged
def search_web(query: str, max_results: int = 5) -> str:
    """Search the web (current information) about airlines, routes, baggage and fare rules, airport guides,
    visas and entry rules, delays, news. Include the airline or airport name in the query. Prefer official
    sources (airline, airport, government). Returns titles, URLs and short snippets."""
    if not query.strip():
        raise ValueError("query is empty.")
    return _web_search(query.strip(), max(1, min(int(max_results), 5)))  # 5 is enough; more results cost tokens


def _check_public_url(url: str) -> None:
    """SSRF protection: only public http(s) hosts."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("only http(s) URLs are allowed.")
    try:
        infos = socket.getaddrinfo(parsed.hostname, None)
    except socket.gaierror:
        raise ValueError(f"cannot resolve host '{parsed.hostname}'.") from None
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            raise ValueError("this URL points to a private or local address and is blocked.")


@ttl_cache(WEB_CACHE_SECONDS)
def _fetch_page_text(url: str) -> str:
    from bs4 import BeautifulSoup

    current = url
    for _ in range(4):  # follow a few redirects manually so every hop is checked
        _check_public_url(current)
        resp = _session().get(current, timeout=HTTP_TIMEOUT, allow_redirects=False)
        if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("Location"):
            current = urljoin(current, resp.headers["Location"])
            continue
        break
    else:
        raise ValueError("too many redirects.")
    if resp.status_code >= 400:
        raise ValueError(f"the page returned HTTP {resp.status_code}.")
    content_type = resp.headers.get("Content-Type", "")
    if "html" not in content_type and "text" not in content_type:
        raise ValueError(f"unsupported content type '{content_type}' (only web pages / text).")
    soup = BeautifulSoup(resp.text[:1_500_000], "html.parser")
    for element in soup(["script", "style", "nav", "footer", "header", "form", "noscript", "svg"]):
        element.decompose()
    text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True))
    if not text:
        return "Error: the page has no readable text (it may need JavaScript)."
    return text


@tool
@logged
def read_webpage(url: str, offset: int = 0) -> str:
    """Open a web page and return its readable text (about 4000 characters per call).
    Use it on official airline / airport / government pages to confirm details (fees, limits, rules)
    instead of trusting search snippets. For long pages call again with a larger offset."""
    text = _fetch_page_text(url.strip())
    if text.startswith("Error"):
        return text
    offset = max(0, int(offset))
    chunk = text[offset: offset + MAX_PAGE_CHARS]
    if not chunk:
        return f"Error: offset {offset} is beyond the end of the page ({len(text)} characters)."
    more = offset + MAX_PAGE_CHARS < len(text)
    return _json({
        "url": url, "characters": f"{offset}-{offset + len(chunk)} of {len(text)}",
        "next_offset": offset + MAX_PAGE_CHARS if more else None,
        "text": chunk,
    })


TOOLS = [find_airport, route_facts, search_flight_fares, track_flight_live, aircraft_near_airport, airport_traffic, search_web, read_webpage]