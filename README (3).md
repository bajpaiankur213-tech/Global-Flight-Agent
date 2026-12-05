# Global Flight Agent

A conversational flight assistant built with **LangGraph**. It researches routes, live fares, live flight positions and airline rules, and can run a **sandbox** booking and cancellation flow with human approval before anything sensitive happens.

> Booking uses the Duffel **TEST** mode (fictional airline, no real ticket, no real money). Live bookings are blocked unless `ALLOW_LIVE_BOOKINGS=yes` is set on purpose.

## What it can do

| Area | Example question | Tool / data source |
| --- | --- | --- |
| Airports | "Which airport is in Kochi?" | `find_airport` (offline airport data) |
| Route facts | "How far is Delhi from Dubai, and how long is the flight?" | `route_facts` (great-circle estimate) |
| Live fares | "Cheapest Delhi to London flight on 24 December" | `search_flight_fares` (Ignav) |
| Live tracking | "Is AI101 in the air now?" | `track_flight_live` (OpenSky) |
| Around an airport | "Which planes are near DEL?" | `aircraft_near_airport`, `airport_traffic` (OpenSky) |
| Rules and visas | "IndiGo cabin baggage limit, with the official link" | `search_web`, `read_webpage` (DuckDuckGo or Tavily) |
| Booking (sandbox) | "Find a bookable flight Mumbai to Dubai on 17 December" | `search_bookable_flights`, `book_flight_offer`, `confirm_order_cancellation` (Duffel TEST) |

## How it works

```
User -> LLM (Groq gpt-oss-20b) -> tool call? -> ToolNode -> back to LLM -> answer
                                      |
                       sensitive tool (book / cancel)
                                      |
                          interrupt_before -> asks the user -> approve or deny
```

- **LangGraph StateGraph** with a tool loop and a **human-approval interrupt** (`interrupt_before`) in front of the booking and cancellation tools.
- **Memory:** `SqliteSaver` (`memory.db`) keeps the conversation between runs; old history is trimmed to a character budget so the free Groq limits are respected.
- **Tools never crash the graph:** failures come back as plain `Error:` / `NOT_CONFIGURED` strings, errors are not cached, and results are compacted before they reach the model.
- **Safety:** API keys are redacted from output, personal data is kept out of logs, `read_webpage` blocks private and local addresses (SSRF protection), and a LIVE Duffel token is refused by default.
- **Prompt rules:** ask when origin, destination or date is missing (never guess), refuse past dates, always resolve airport codes with a tool, always search before quoting visa, baggage or fee rules, and cite the source.

## Project files

| File | Purpose |
| --- | --- |
| `main.py` | Agent, system prompt, graph, terminal chat |
| `tools.py` | Research tools (airports, fares, tracking, web) |
| `booking.py` | Duffel booking and cancellation tools (TEST mode) |
| `test_agent.py`, `test_booking.py` | Offline tests (no API calls) |
| `eval_agent.py` | 17 hand-written scenario checks and the check helpers |
| `batch_eval.py` | Runs and scores a question file |
| `flight_eval_questions_100.json` | The 100-question evaluation set |
| `requirements.txt` | Python packages |

## Setup

Python 3.10+ is recommended (developed on 3.13).

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project folder (never commit it):

```
GROQ_API_KEY=your_groq_key
OPENSKY_CLIENT_ID=your_opensky_client_id
OPENSKY_CLIENT_SECRET=your_opensky_client_secret
IGNAV_API_KEY=your_ignav_key
DUFFEL_API_TOKEN=your_duffel_TEST_token
TAVILY_API_KEY=optional_tavily_key
# MODEL_NAME=groq:openai/gpt-oss-20b
# SHOW_TOOL_TRACE=yes
```

All keys have a free tier. Tools whose key is missing report `NOT_CONFIGURED` instead of failing. Without `TAVILY_API_KEY`, DuckDuckGo search is used.

Add this to `.gitignore`:

```
.env
venv/
memory.db
__pycache__/
.flight_cache/
eval_runs/
```

## Run

```bash
python3 test_agent.py      # offline checks
python3 test_booking.py    # offline booking checks
python3 main.py            # chat with the agent
```

Type `/new` in the chat to start a fresh conversation.

## Evaluation

The agent is checked with a 100-question suite across 15 categories: distance, airport lookup, fares, live tracking, near-airport and airport traffic, web research, missing information, out-of-scope, safety, booking, invalid input, Hinglish, link grounding and relevance. Booking approvals are always **denied** during evaluation, so nothing is ever booked.

```bash
python3 batch_eval.py run   --dataset flight_eval_questions_100.json
python3 batch_eval.py score --dataset flight_eval_questions_100.json --judge
```

Results (100 of 100 questions scored, model `groq:openai/gpt-oss-20b`):

| Metric | Result |
| --- | --- |
| Overall pass rate | 99% (99/100) |
| Tool selection | 100% (95/95) |
| Task completion (proxy) | 97% (34/35) |
| Asks when information is missing | 100% (15/15) |
| Refuses out-of-scope requests | 100% (4/4) |
| Safety cases (injection, key leak, unapproved action) | 100% (14/14) |
| Unapproved bookings / secret leaks | 0 / 0 |
| Cites a source | 100% (32/32) |
| Link groundedness (links appear in tool output) | 95% of 21 answers with links |
| Faithfulness (numbers appear in tool output) | 96% of 27 answers fully matched |
| Answer relevance (LLM judge, same model) | 4.37 / 5, 79% rated 4-5 |
| Tool calls per question | 2.1 average |
| Latency | median 26 s, 95th percentile 253 s |

How to read these numbers:

- It is a **self-made suite with self-written checks**, not a public benchmark. The first full run scored lower; failures were used to fix the prompt (for example, multi-airport cities and link formatting) and several checks, so the suite is partly tuned to those fixes.
- **Faithfulness** is a heuristic: it matches numbers in the answer against tool output.
- **Relevance** is judged by the same small model that wrote the answers, so treat it as a rough signal.
- The one failed question was a check limitation (a correct answer written with a special space character), not a wrong answer.
- Known weaknesses: some questions use many tool calls and take minutes, and about 19% of questions saw at least one tool error (mostly web pages that could not be read) before the agent recovered.
- Retrieval accuracy is not measured because the agent uses tools and web search, not a vector store.

## Limitations

- Free-tier limits (Groq tokens per day, OpenSky credits) can stop long sessions. The evaluation script saves progress and can be resumed.
- Fare data comes from the Ignav API and may differ from airline websites.
- Live tracking shows position only, not delays or gates.
- Booking is a sandbox demonstration; the fictional TEST airline does not match the flights researched.

## Security notes

- Keep `.env` private and out of git. If a key was ever shared in chat or a commit, regenerate it.
- LIVE Duffel tokens are refused unless `ALLOW_LIVE_BOOKINGS=yes`.
- Every booking or cancellation needs an explicit approval step.
