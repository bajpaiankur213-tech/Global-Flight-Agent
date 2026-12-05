"""Offline tests for the flight research agent (no API keys, no internet).

HTTP calls are replaced by fakes and the LLM by a scripted model.  Run:  python test_agent.py
"""

import json
import os
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

import tools
import main


def check(condition, label):
    print(("PASS  " if condition else "FAIL  ") + label)
    if not condition:
        sys.exit(1)


class FakeResponse:
    def __init__(self, status=200, data=None, text="", headers=None):
        self.status_code, self._data, self.text = status, data, text
        self.headers = headers or {"Content-Type": "application/json"}

    def json(self):
        return self._data


class FakeSession:
    """Records calls and returns queued responses."""

    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def _next(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        return self.responses.pop(0)

    def get(self, url, **kwargs):
        return self._next("GET", url, **kwargs)

    def post(self, url, **kwargs):
        return self._next("POST", url, **kwargs)


def use_session(session):
    tools._session = lambda: session
    tools._CACHE.clear()


class ScriptedModel(BaseChatModel):
    script: list = Field(default_factory=list)

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if not self.script:
            raise AssertionError("scripted model ran out of messages")
        return ChatResult(generations=[ChatGeneration(message=self.script.pop(0))])


def call(name, _id, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": _id}])


FUTURE = (date.today() + timedelta(days=30)).isoformat()


def test_offline_tools():
    rows = json.loads(tools.find_airport.invoke({"query": "DEL"}))
    check(rows[0]["iata"] == "DEL" and rows[0]["country"] == "IN", "find_airport by IATA code")
    codes = {r["iata"] for r in json.loads(tools.find_airport.invoke({"query": "London"}))}
    check({"LHR", "LGW", "STN"} <= codes, "find_airport('London') lists the London airports")
    check("DEL" in {r["iata"] for r in json.loads(tools.find_airport.invoke({"query": "Delhi"}))}, "find_airport matches state name (Delhi -> DEL)")
    check("No airport found" in tools.find_airport.invoke({"query": "zzzzqqq"}), "unknown place says no airport found")

    facts = json.loads(tools.route_facts.invoke({"origin": "DEL", "destination": "LHR"}))
    check(6500 < facts["distance_km"] < 6900, f"route_facts DEL-LHR distance is realistic ({facts['distance_km']} km)")
    check("estimate" in facts["estimated_nonstop_time"], "route_facts labels flight time as an estimate")
    check(tools.route_facts.invoke({"origin": "XXX", "destination": "LHR"}).startswith("Error"), "route_facts rejects unknown code")


def test_fares():
    os.environ.pop("IGNAV_API_KEY", None)
    use_session(FakeSession([]))
    out = tools.search_flight_fares.invoke({"origin": "DEL", "destination": "LHR", "departure_date": FUTURE})
    check(out.startswith("NOT_CONFIGURED"), "fares: missing key -> NOT_CONFIGURED (agent can fall back)")

    os.environ["IGNAV_API_KEY"] = "test-secret-key-123"
    api = {
        "observed_at": "2026-11-05T10:00:00Z",
        "itineraries": [
            {"price": {"amount": 650, "currency": "USD", "status": "verified"}, "cabin_class": "economy",
             "outbound": {"carrier": "Air India", "duration_minutes": 580, "segments": [
                 {"marketing_carrier_code": "AI", "flight_number": "161", "departure_airport": "DEL",
                  "departure_time_local": f"{FUTURE}T02:00:00", "arrival_airport": "LHR", "arrival_time_local": f"{FUTURE}T07:30:00"}]}},
            {"price": {"amount": 480, "currency": "USD", "status": "verified"}, "cabin_class": "economy",
             "outbound": {"carrier": "Turkish Airlines", "duration_minutes": 900, "segments": [
                 {"marketing_carrier_code": "TK", "flight_number": "715", "departure_airport": "DEL", "departure_time_local": f"{FUTURE}T04:00:00",
                  "arrival_airport": "IST", "arrival_time_local": f"{FUTURE}T09:00:00"},
                 {"marketing_carrier_code": "TK", "flight_number": "1981", "departure_airport": "IST", "departure_time_local": f"{FUTURE}T11:00:00",
                  "arrival_airport": "LHR", "arrival_time_local": f"{FUTURE}T13:00:00"}]}},
        ],
    }
    session = FakeSession([FakeResponse(200, api)])
    use_session(session)
    args = {"origin": "del", "destination": "lhr", "departure_date": FUTURE, "market": "us"}
    out = json.loads(tools.search_flight_fares.invoke(args))
    check(out["cheapest_first"][0]["airline"] == "Turkish Airlines", "fares sorted cheapest first")
    check(out["cheapest_first"][0]["stops"] == 1 and out["cheapest_first"][0]["via"] == ["IST"], "stops and layover computed")
    method, url, kwargs = session.calls[0]
    check(kwargs["headers"]["X-Api-Key"] == "test-secret-key-123" and kwargs["json"]["market"] == "US", "request uses key header and market")
    tools.search_flight_fares.invoke(args)
    check(len(session.calls) == 1, "second identical search is served from cache (no extra API call)")

    past = (date.today() - timedelta(days=1)).isoformat()
    check(tools.search_flight_fares.invoke({"origin": "DEL", "destination": "LHR", "departure_date": past}).startswith("Error"), "past date rejected")
    check(tools.search_flight_fares.invoke({"origin": "DEL", "destination": "DEL", "departure_date": FUTURE}).startswith("Error"), "same origin/destination rejected")
    check(tools.search_flight_fares.invoke({"origin": "DEL", "destination": "LHR", "departure_date": "12-25-2026"}).startswith("Error"), "bad date format rejected")

    use_session(FakeSession([FakeResponse(429, {}, text="slow down")]))
    out = tools.search_flight_fares.invoke({"origin": "DEL", "destination": "BOM", "departure_date": FUTURE})
    check(out.startswith("Error") and "rate limit" in out, "HTTP 429 becomes a readable error")
    use_session(FakeSession([FakeResponse(200, {"itineraries": []})]))
    check("No fares found" in tools.search_flight_fares.invoke({"origin": "DEL", "destination": "GOI", "departure_date": FUTURE}), "empty result handled")
    os.environ.pop("IGNAV_API_KEY")


tools_airlines_original = tools._airlines


def test_opensky_tools():
    for var in ("OPENSKY_CLIENT_ID", "OPENSKY_CLIENT_SECRET"):
        os.environ.pop(var, None)
    tools._CACHE.clear()
    tools._TOKEN.update(value=None, expires=0.0)

    # airline list parsing (OpenFlights format, \\N = null)
    dat = '1,"Air India",\\N,"AI","AIC","AIR INDIA","India","Y"\n2,"Old Air",\\N,"OA","OLD","X","India","N"\n3,"NoIata",\\N,"\\N","NIA","X","India","Y"\n'
    by_iata, names = tools._parse_airlines(dat)
    check(by_iata == {"AI": "AIC"} and names == {"AIC": "Air India", "NIA": "NoIata"}, "airline list: active only, nulls skipped")

    tools._airlines = lambda: ({"AI": "AIC", "EK": "UAE"}, {"AIC": "Air India", "UAE": "Emirates"})
    state = ["800c1d", "AIC101  ", "India", 1700000000, 1700000020, 77.1, 28.6, 10000.0, False, 250.0, 90.0, 0.0, None, 10100.0, None, False, 0]
    now = {"time": 1700000030, "states": [state, ["abc", "OTHER1", "X"] + [None] * 14]}

    # IATA flight number -> callsign, one global request, parsed output
    session = FakeSession([FakeResponse(200, now)])
    use_session(session)
    out = json.loads(tools.track_flight_live.invoke({"flight_number": " ai 101 "}))
    plane = out["aircraft"][0]
    check(plane["callsign"] == "AIC101" and plane["airline"] == "Air India", "AI101 -> AIC101 matched, airline named")
    check(plane["speed_kmh"] == 900 and plane["altitude_m"] == 10100 and plane["seconds_since_last_signal"] == 10, "units converted")
    check(plane["registered_country"] == "India" and "origin" not in plane, "registration country not presented as the route")
    check(session.calls[0][1].endswith("/states/all"), "global states endpoint used")
    tools._session = lambda: FakeSession([])  # no responses left: only the cache can answer
    check("AIC101" in tools.track_flight_live.invoke({"flight_number": "AI101"}), "second lookup served from cache")

    # direct callsign, unknown airline, bad input, no signal
    tools._CACHE.clear()
    use_session(FakeSession([FakeResponse(200, now)]))
    check("AIC101" in tools.track_flight_live.invoke({"flight_number": "AIC101"}), "ICAO callsign accepted")
    check(tools.track_flight_live.invoke({"flight_number": "ZZ12"}).startswith("Error"), "unknown airline code explained")
    check(tools.track_flight_live.invoke({"flight_number": "hello world"}).startswith("Error"), "invalid flight number rejected")
    tools._CACHE.clear()
    use_session(FakeSession([FakeResponse(200, now)]))
    check("No live signal" in tools.track_flight_live.invoke({"flight_number": "EK202"}), "no live signal explained")

    # rate limit and refusal
    tools._CACHE.clear()
    use_session(FakeSession([FakeResponse(429, {}, headers={"X-Rate-Limit-Retry-After-Seconds": "3600"})]))
    out = tools.track_flight_live.invoke({"flight_number": "AI102"})
    check(out.startswith("Error") and "3600" in out, "429 -> readable error with retry time")

    # nearby aircraft: bounding box parameters
    tools._CACHE.clear()
    session = FakeSession([FakeResponse(200, now)])
    use_session(session)
    out = json.loads(tools.aircraft_near_airport.invoke({"airport": "blr", "radius_km": 9999}))
    params = session.calls[0][2]["params"]
    check(out["radius_km"] == 200 and params["lamin"] < 12.95 < params["lamax"], "radius clamped, bbox built around airport")
    check(out["aircraft_in_range"] == 2, "nearby aircraft listed")

    # arrivals/departures
    tools._CACHE.clear()
    rows = [{"callsign": "AIC102 ", "estDepartureAirport": "VIDP", "estArrivalAirport": "VABB", "firstSeen": 1700000000, "lastSeen": 1700007200}]
    session = FakeSession([FakeResponse(200, rows)])
    use_session(session)
    out = json.loads(tools.airport_traffic.invoke({"airport": "BOM", "direction": "arrivals", "hours": 500}))
    check(session.calls[0][1].endswith("/flights/arrival") and session.calls[0][2]["params"]["airport"] == "VABB", "arrival endpoint + ICAO code")
    check(out["window_hours"] == 48 and out["flights"][0]["airline"] == "Air India", "hours clamped, airline named")
    check("(DEL)" in out["flights"][0]["from"], "ICAO code mapped to airport name")
    check(tools.airport_traffic.invoke({"airport": "BOM", "direction": "sideways"}).startswith("Error"), "invalid direction rejected")
    tools._CACHE.clear()
    use_session(FakeSession([FakeResponse(404, {})]))
    check("No arrivals" in tools.airport_traffic.invoke({"airport": "DEL"}), "404 = no data, explained")
    tools._CACHE.clear()
    use_session(FakeSession([FakeResponse(403, {})]))
    out = tools.airport_traffic.invoke({"airport": "HYD", "direction": "departures"})
    check(out.startswith("Error") and "OPENSKY_CLIENT_ID" in out, "403 -> tells the user to add OpenSky credentials")

    # OAuth: token fetched once, reused; secrets redacted from errors
    tools._CACHE.clear()
    os.environ["OPENSKY_CLIENT_ID"], os.environ["OPENSKY_CLIENT_SECRET"] = "cid", "opensky-secret-999"
    session = FakeSession([FakeResponse(200, {"access_token": "tok", "expires_in": 1800}), FakeResponse(200, now), FakeResponse(200, now)])
    use_session(session)
    tools.track_flight_live.invoke({"flight_number": "AI101"})
    tools._CACHE.clear()
    tools.track_flight_live.invoke({"flight_number": "AI101"})
    posts = [c for c in session.calls if c[0] == "POST"]
    check(len(posts) == 1, "OAuth token fetched once and cached")
    check(session.calls[1][2]["headers"]["Authorization"] == "Bearer tok", "bearer token sent")

    class Boom(FakeSession):
        def get(self, url, **kwargs):
            raise RuntimeError(f"failed with secret {os.environ['OPENSKY_CLIENT_SECRET']}")

    tools._CACHE.clear()
    use_session(Boom([]))
    out = tools.track_flight_live.invoke({"flight_number": "AI103"})
    check(out.startswith("Error") and "opensky-secret-999" not in out, "client secret redacted from error messages")
    for var in ("OPENSKY_CLIENT_ID", "OPENSKY_CLIENT_SECRET"):
        os.environ.pop(var, None)
    tools._TOKEN.update(value=None, expires=0.0)
    tools._airlines = tools_airlines_original


def test_web_tools():
    os.environ.pop("TAVILY_API_KEY", None)
    import ddgs

    class FakeDDGS:
        def text(self, query, max_results=5):
            return [{"title": "Air India baggage", "href": "https://www.airindia.com/baggage", "body": "Free baggage allowance " * 40}]

    original = ddgs.DDGS
    ddgs.DDGS = FakeDDGS
    tools._CACHE.clear()
    out = json.loads(tools.search_web.invoke({"query": "Air India baggage allowance"}))
    ddgs.DDGS = original
    check(out["engine"] == "DuckDuckGo" and out["results"][0]["url"].startswith("https://www.airindia"), "search_web returns title/url/snippet")
    check(len(out["results"][0]["snippet"]) <= 300, "snippets are shortened")

    for bad in ["http://127.0.0.1:8000/admin", "http://localhost/x", "file:///etc/passwd", "http://169.254.169.254/latest/meta-data"]:
        result = tools.read_webpage.invoke({"url": bad})
        check(result.startswith("Error"), f"read_webpage blocks {bad}")

    real_getaddrinfo = tools.socket.getaddrinfo
    tools.socket.getaddrinfo = lambda host, port, *a, **k: [(2, 1, 6, "", ("93.184.216.34", 0))]
    html = "<html><head><style>x{}</style></head><body><nav>menu</nav><h1>Baggage</h1><p>" + ("Cabin bag 7 kg. " * 400) + "</p><script>evil()</script></body></html>"
    session = FakeSession([FakeResponse(200, text=html, headers={"Content-Type": "text/html"})])
    use_session(session)
    page = json.loads(tools.read_webpage.invoke({"url": "https://example.com/baggage"}))
    check("Cabin bag 7 kg" in page["text"] and "evil" not in page["text"] and "menu" not in page["text"], "read_webpage extracts text and strips scripts/nav")
    check(len(page["text"]) <= tools.MAX_PAGE_CHARS and page["next_offset"] == tools.MAX_PAGE_CHARS, "long page is paginated")
    page2 = json.loads(tools.read_webpage.invoke({"url": "https://example.com/baggage", "offset": page["next_offset"]}))
    check(len(session.calls) == 1 and page2["text"] != page["text"], "second page chunk served from cache")

    redirect = FakeResponse(302, headers={"Location": "http://10.0.0.5/internal"})
    use_session(FakeSession([redirect]))
    calls = {"n": 0}

    def resolver(host, port, *a, **k):
        calls["n"] += 1
        return [(2, 1, 6, "", ("93.184.216.34" if host == "example.com" else "10.0.0.5", 0))]

    tools.socket.getaddrinfo = resolver
    check(tools.read_webpage.invoke({"url": "https://example.com/redir"}).startswith("Error"), "redirect to a private address is blocked")
    tools.socket.getaddrinfo = real_getaddrinfo


def test_history_and_graph():
    big = "x" * 5000
    msgs = [HumanMessage(content="q1", id="h1"), ToolMessage(content=big, tool_call_id="t1", id="t1"), AIMessage(content="a1", id="a1"),
            HumanMessage(content="q2", id="h2"), ToolMessage(content=big, tool_call_id="t2", id="t2")]
    prepared = main.prepare_history(msgs)
    check(len(prepared[1].content) < 1500 and len(prepared[4].content) == 5000, "old tool results shortened, current ones kept")

    tmp = Path(tempfile.mkdtemp())
    main.MEMORY_PATH = tmp / "memory.db"
    model = ScriptedModel()
    model.script[:] = [
        call("find_airport", "c1", query="Mumbai"),
        call("route_facts", "c2", origin="DEL", destination="BOM"),
        AIMessage(content="Delhi to Mumbai is about 1,150 km. Sources: offline airport dataset."),
    ]
    graph = main.build_graph(model, main.make_checkpointer())
    config = {"configurable": {"thread_id": "t"}, "recursion_limit": 30}
    result = graph.invoke({"messages": [("user", "How far is Delhi from Mumbai?")]}, config)
    names = [tm.name for tm in result["messages"] if isinstance(tm, ToolMessage)]
    check(names == ["find_airport", "route_facts"], "agent loop ran two tools then answered")
    check("1,150 km" in result["messages"][-1].content, "final answer returned")

    graph2 = main.build_graph(ScriptedModel(), main.make_checkpointer())
    check(len(graph2.get_state(config).values["messages"]) == 6, "conversation resumes from memory.db after a restart")

    unknown = ScriptedModel()
    unknown.script[:] = [call("does_not_exist", "c9"), AIMessage(content="Sorry, I could not do that.")]
    graph3 = main.build_graph(unknown)
    res = graph3.invoke({"messages": [("user", "hi")]}, {"configurable": {"thread_id": "u"}})
    check(isinstance(res["messages"][-1], AIMessage), "unknown tool name does not crash the graph")


if __name__ == "__main__":
    test_offline_tools()
    test_fares()
    test_opensky_tools()
    test_web_tools()
    test_history_and_graph()
    print("\nAll checks passed.")