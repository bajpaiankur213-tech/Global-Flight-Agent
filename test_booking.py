"""Offline tests for the booking side of the agent (no API keys, no internet).

Duffel is replaced by a fake HTTP session and the LLM by a scripted model.  Run:  python test_booking.py
"""

import json
import logging
import os
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage

import booking
import main
import tools
from test_agent import FakeResponse, FakeSession, ScriptedModel, call, check, use_session

FUTURE = (date.today() + timedelta(days=30)).isoformat()
RETURN = (date.today() + timedelta(days=37)).isoformat()
TRAVELLER = {"title": "Mr", "given_name": "Aman", "family_name": "Sharma", "gender": "M",
             "born_on": "1995-04-12", "email": "aman@example.com", "phone_number": "+91 98765-43210"}


def seg(origin, dest, dep, arr, carrier="ZZ", number="1234"):
    return {"origin": {"iata_code": origin}, "destination": {"iata_code": dest}, "departing_at": dep, "arriving_at": arr,
            "marketing_carrier": {"iata_code": carrier}, "marketing_carrier_flight_number": number}


def offer(oid="off_0000AAAA1111", amount="420.50", pax=1, stops=0):
    segments = [seg("DEL", "LHR", f"{FUTURE}T02:00:00", f"{FUTURE}T07:30:00", "ZZ", "100")]
    if stops:
        segments = [seg("DEL", "DXB", f"{FUTURE}T02:00:00", f"{FUTURE}T04:30:00", "ZZ", "101"),
                    seg("DXB", "LHR", f"{FUTURE}T06:00:00", f"{FUTURE}T10:30:00", "ZZ", "102")]
    return {"id": oid, "total_amount": amount, "total_currency": "GBP", "expires_at": f"{FUTURE}T00:00:00Z",
            "owner": {"name": "Duffel Airways"}, "slices": [{"segments": segments, "duration": "PT9H"}],
            "passengers": [{"id": f"pas_{i:05d}abcde", "type": "adult"} for i in range(pax)]}


def order(oid="ord_0000BBBB2222", cancel=True):
    return {"id": oid, "booking_reference": "ABC123", "total_amount": "420.50", "total_currency": "GBP",
            "slices": offer()["slices"], "available_actions": ["cancel"] if cancel else [],
            "passengers": [{"given_name": "Aman", "family_name": "Sharma"}]}


def data(payload):
    return FakeResponse(200, {"data": payload})


def setup(tmp):
    booking.DATA_PATH = tmp / "agent_data.db"
    os.environ["DUFFEL_API_TOKEN"] = "duffel_test_secret_token_123"
    os.environ.pop("ALLOW_LIVE_BOOKINGS", None)


def test_mode_and_search(tmp):
    os.environ.pop("DUFFEL_API_TOKEN", None)
    use_session(FakeSession([]))
    for tool_call, args in [
        (booking.search_bookable_flights, {"origin": "DEL", "destination": "LHR", "departure_date": FUTURE}),
        (booking.book_flight_offer, {"offer_id": "off_0000AAAA1111", "travellers": [TRAVELLER]}),
        (booking.get_cancellation_quote, {"order_id": "ord_0000BBBB2222"}),
    ]:
        check(tool_call.invoke(args).startswith("NOT_CONFIGURED"), f"{tool_call.name}: no token -> NOT_CONFIGURED")

    setup(tmp)
    check(booking.booking_mode() == "test" and "TEST MODE" in booking.mode_label(), "duffel_test_ token -> TEST mode")

    session = FakeSession([data({"offers": [offer("off_0000AAAA1111", "900.00"), offer("off_0000CCCC3333", "420.50", stops=1)]})])
    use_session(session)
    args = {"origin": "del", "destination": "lhr", "departure_date": FUTURE, "return_date": RETURN, "adults": 2, "cabin_class": "Economy", "max_connections": 1}
    out = json.loads(booking.search_bookable_flights.invoke(args))
    method, url, kw = session.calls[0]
    body = kw["json"]["data"]
    check(url.endswith("/air/offer_requests") and kw["params"] == {"return_offers": "true"}, "offer request goes to the right endpoint")
    check(kw["headers"]["Authorization"] == "Bearer duffel_test_secret_token_123" and kw["headers"]["Duffel-Version"] == "v2", "auth and version headers sent")
    check(len(body["slices"]) == 2 and body["slices"][1]["origin"] == "LHR" and len(body["passengers"]) == 2 and body["cabin_class"] == "economy",
          "return trip = 2 slices, 2 adults, cabin lower-cased")
    check(out["cheapest_first"][0]["offer_id"] == "off_0000CCCC3333" and out["cheapest_first"][0]["slices"][0]["stops"] == 1, "offers sorted cheapest first, stops counted")
    check("TEST MODE" in out["mode"], "search result states TEST mode")

    past = (date.today() - timedelta(days=2)).isoformat()
    for bad, label in [({"origin": "DEL", "destination": "LHR", "departure_date": past}, "past date"),
                       ({"origin": "DEL", "destination": "LHR", "departure_date": FUTURE, "adults": 0}, "0 adults"),
                       ({"origin": "DEL", "destination": "LHR", "departure_date": FUTURE, "cabin_class": "luxury"}, "bad cabin"),
                       ({"origin": "DEL", "destination": "LHR", "departure_date": FUTURE, "return_date": past}, "return before departure"),
                       ({"origin": "DEL", "destination": "ZZZ", "departure_date": FUTURE}, "unknown airport")]:
        check(booking.search_bookable_flights.invoke(bad).startswith("Error"), f"search rejects {label}")

    use_session(FakeSession([FakeResponse(422, {"errors": [{"message": "Slices are invalid", "title": "x"}]})]))
    out = booking.search_bookable_flights.invoke({"origin": "DEL", "destination": "BOM", "departure_date": FUTURE})
    check(out.startswith("Error") and "Slices are invalid" in out, "Duffel error body becomes a readable message")
    use_session(FakeSession([FakeResponse(401, {"errors": [{"message": "bad token"}]})]))
    check("invalid or expired" in booking.search_bookable_flights.invoke({"origin": "DEL", "destination": "BOM", "departure_date": FUTURE}), "HTTP 401 explained")


def test_booking_flow(tmp):
    setup(tmp)
    session = FakeSession([data(offer(pax=1)), data(order())])
    use_session(session)
    out = json.loads(booking.book_flight_offer.invoke({"offer_id": "off_0000AAAA1111", "travellers": [TRAVELLER]}))
    check(out["result"] == "BOOKED" and out["booking_reference"] == "ABC123" and "TEST MODE" in out["mode"], "booking returns reference and TEST label")
    (m1, url1, _), (m2, url2, kw2) = session.calls
    check(m1 == "GET" and url1.endswith("/air/offers/off_0000AAAA1111"), "offer is re-fetched fresh before ordering")
    sent = kw2["json"]["data"]
    check(url2.endswith("/air/orders") and sent["type"] == "instant" and sent["selected_offers"] == ["off_0000AAAA1111"], "order body: instant + selected offer")
    check(sent["payments"] == [{"type": "balance", "currency": "GBP", "amount": "420.50"}], "payment equals the fresh offer total")
    p = sent["passengers"][0]
    check(p["id"] == "pas_00000abcde" and p["title"] == "mr" and p["gender"] == "m" and p["phone_number"] == "+919876543210", "passenger id mapped; title/gender/phone normalised")

    rows = json.loads(booking.list_my_bookings.invoke({}))
    check(rows[0]["order_id"] == "ord_0000BBBB2222" and rows[0]["status"] == "CONFIRMED" and rows[0]["mode"] == "test", "booking stored locally")

    bad_cases = [
        ({"offer_id": "off_0000AAAA1111", "travellers": [{**TRAVELLER, "email": "nope"}]}, "bad email"),
        ({"offer_id": "off_0000AAAA1111", "travellers": [{**TRAVELLER, "phone_number": "9876543210"}]}, "phone without country code"),
        ({"offer_id": "off_0000AAAA1111", "travellers": [{**TRAVELLER, "born_on": "2999-01-01"}]}, "birth date in the future"),
        ({"offer_id": "off_0000AAAA1111", "travellers": [{**TRAVELLER, "born_on": "12/04/1995"}]}, "birth date wrong format"),
        ({"offer_id": "../../etc/passwd", "travellers": [TRAVELLER]}, "malicious offer id"),
    ]
    for args, label in bad_cases:
        use_session(FakeSession([]))
        res = booking.book_flight_offer.invoke(args)
        check(res.startswith("Error"), f"booking rejects {label} before any API call")

    use_session(FakeSession([data(offer(pax=2))]))
    res = booking.book_flight_offer.invoke({"offer_id": "off_0000AAAA1111", "travellers": [TRAVELLER]})
    check(res.startswith("Error") and "2 passenger" in res, "traveller count must match the offer")

    use_session(FakeSession([FakeResponse(422, {"errors": [{"message": "The offer is no longer available"}]})]))
    res = booking.book_flight_offer.invoke({"offer_id": "off_0000AAAA1111", "travellers": [TRAVELLER]})
    check("no longer available" in res, "expired offer explained")

    os.environ["DUFFEL_API_TOKEN"] = "duffel_live_realtoken_999"
    use_session(FakeSession([]))
    res = booking.book_flight_offer.invoke({"offer_id": "off_0000AAAA1111", "travellers": [TRAVELLER]})
    check(res.startswith("Error") and "LIVE" in res, "LIVE token is blocked by default (no real money by accident)")
    os.environ["DUFFEL_API_TOKEN"] = "duffel_test_secret_token_123"


def test_cancellation(tmp):
    setup(tmp)
    session = FakeSession([data(order(cancel=False))])
    use_session(session)
    res = booking.get_cancellation_quote.invoke({"order_id": "ord_0000BBBB2222"})
    check(res.startswith("Error") and "cannot be cancelled" in res and len(session.calls) == 1, "non-cancellable order: no quote requested")

    quote = {"id": "ore_0000DDDD4444", "order_id": "ord_0000BBBB2222", "refund_amount": "380.00", "refund_currency": "GBP",
             "refund_to": "original_form_of_payment", "expires_at": f"{FUTURE}T00:00:00Z"}
    session = FakeSession([data(order()), data(quote)])
    use_session(session)
    out = json.loads(booking.get_cancellation_quote.invoke({"order_id": "ord_0000BBBB2222"}))
    check(out["refund"] == "380.00 GBP" and "QUOTE ONLY" in out["status"], "quote shows the refund and says nothing is cancelled yet")
    check(session.calls[1][1].endswith("/air/order_cancellations") and session.calls[1][2]["json"] == {"data": {"order_id": "ord_0000BBBB2222"}}, "quote request body is correct")
    check(json.loads(booking.list_my_bookings.invoke({}))[0]["status"] == "CONFIRMED", "quote alone does not change the booking")

    session = FakeSession([data({**quote, "confirmed_at": f"{FUTURE}T01:00:00Z"})])
    use_session(session)
    out = json.loads(booking.confirm_order_cancellation.invoke({"cancellation_id": "ore_0000DDDD4444"}))
    check(session.calls[0][1].endswith("/air/order_cancellations/ore_0000DDDD4444/actions/confirm"), "confirm endpoint is correct")
    check(out["result"] == "CANCELLED" and json.loads(booking.list_my_bookings.invoke({}))[0]["status"] == "CANCELLED", "confirmed cancellation updates the local record")

    use_session(FakeSession([data(order())]))
    details = json.loads(booking.get_booking_details.invoke({"order_id": "ord_0000BBBB2222"}))
    check(details["can_cancel"] is True and details["passengers"] == ["Aman Sharma"], "booking details parsed")


def test_profile_and_privacy(tmp):
    setup(tmp)
    check("No saved" in booking.get_traveller_profile.invoke({}), "no profile saved yet")
    args = {k: TRAVELLER[k] for k in ("title", "given_name", "family_name", "gender", "born_on", "email", "phone_number")}
    check("Saved traveller profile" in booking.save_traveller_profile.invoke(args), "profile saved")
    saved = json.loads(booking.get_traveller_profile.invoke({}))
    check(saved["given_name"] == "Aman" and saved["phone_number"] == "+919876543210", "profile read back (normalised)")

    log_file = tmp / "test.log"
    handler = logging.FileHandler(log_file)
    tools.logger.addHandler(handler)
    tools.logger.setLevel(logging.INFO)
    use_session(FakeSession([data(offer()), data(order("ord_0000EEEE5555"))]))
    booking.book_flight_offer.invoke({"offer_id": "off_0000AAAA1111", "travellers": [TRAVELLER]})
    booking.save_traveller_profile.invoke(args)
    handler.flush()
    tools.logger.removeHandler(handler)
    text = log_file.read_text()
    check("book_flight_offer" in text and "aman@example.com" not in text and "Sharma" not in text and "9876543210" not in text,
          "personal data never appears in the log file")
    check("duffel_test_secret_token_123" not in booking._redact("error with duffel_test_secret_token_123"), "Duffel token is redacted")


def test_graph_approval(tmp):
    setup(tmp)
    model = ScriptedModel()
    graph = main.build_graph(model)
    config = {"configurable": {"thread_id": "g1"}, "recursion_limit": 40}

    # research tools do not need approval
    model.script[:] = [call("find_airport", "a1", query="Mumbai"), AIMessage(content="Mumbai has BOM.")]
    graph.invoke({"messages": [("user", "airport for Mumbai?")]}, config)
    check(not graph.get_state(config).next, "research tool runs without approval")

    # booking pauses; deny -> nothing is booked
    session = FakeSession([])
    use_session(session)
    model.script[:] = [call("book_flight_offer", "b1", offer_id="off_0000AAAA1111", travellers=[TRAVELLER]), AIMessage(content="Okay, not booking.")]
    graph.invoke({"messages": [("user", "yes, book it")]}, config)
    state = graph.get_state(config)
    check(state.next == ("sensitive_tools",) and not session.calls, "booking pauses BEFORE any API call")
    pending = state.values["messages"][-1].tool_calls
    graph.invoke({"messages": [ToolMessage(content="Action denied by the user.", tool_call_id=c["id"]) for c in pending]}, config)
    check(not graph.get_state(config).next and not session.calls, "denied booking never reaches the API")

    # booking pauses; approve -> order created
    session = FakeSession([data(offer()), data(order("ord_0000FFFF6666"))])
    use_session(session)
    model.script[:] = [call("book_flight_offer", "b2", offer_id="off_0000AAAA1111", travellers=[TRAVELLER]), AIMessage(content="Booked, reference ABC123.")]
    graph.invoke({"messages": [("user", "book it again")]}, config)
    check(graph.get_state(config).next == ("sensitive_tools",), "booking pauses again for approval")
    graph.invoke(None, config)  # human approved
    check(not graph.get_state(config).next and len(session.calls) == 2, "approved booking runs and the agent continues")
    last = graph.get_state(config).values["messages"][-1]
    check("ABC123" in last.content, "agent reports the booking reference")

    # cancellation confirm also pauses
    model.script[:] = [call("confirm_order_cancellation", "c1", cancellation_id="ore_0000DDDD4444")]
    graph.invoke({"messages": [("user", "yes cancel it")]}, config)
    check(graph.get_state(config).next == ("sensitive_tools",), "confirming a cancellation pauses for approval")

    use_session(FakeSession([data(offer())]))
    lines = booking.describe_action({"name": "book_flight_offer", "args": {"offer_id": "off_0000AAAA1111", "travellers": [TRAVELLER]}})
    check(any("420.50 GBP" in l for l in lines) and any("Aman Sharma" in l for l in lines), "approval screen shows price, flight and travellers")


if __name__ == "__main__":
    tmp = Path(tempfile.mkdtemp())
    test_mode_and_search(tmp)
    test_booking_flow(tmp)
    test_cancellation(tmp)
    test_profile_and_privacy(tmp)
    test_graph_approval(tmp)
    print("\nAll booking checks passed.")