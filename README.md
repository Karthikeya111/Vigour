# ✈️ AI Travel Planner — Multi-Agent System

Built with **LangGraph**, **FastAPI**, and **Gemini 2.5 Flash**. You submit a travel request, two AI agents do the research and planning, and then the workflow pauses and waits for you to review the itinerary before it finalizes anything.

---

## Architecture

```
User Request (POST /plan)
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│                     LangGraph Orchestrator                    │
│                                                               │
│   START ──► Research Agent ──► Planner Agent                  │
│                                      │                        │
│                               ┌──────▼──────┐                 │
│                               │    HITL     │ ◄── PAUSE       │
│                               │  Interrupt  │                 │
│                               └──────┬──────┘                 │
│                    ┌─────────────────┼────────────────────┐   │
│                 approve          reject / modify           │   │
│                    │                 │                     │   │
│               Finalize ──► END   Planner Agent             │   │
│                             (revision loop, max 3 rounds)  │   │
└───────────────────────────────────────────────────────────────┘
```

### Agents

**Orchestrator** — `agents/orchestrator.py`
- LangGraph `StateGraph` with `MemorySaver` checkpoint (persists state across HTTP requests)
- `interrupt_before=["human_review"]` pauses execution for HITL
- Conditional routing: approve → finalize | reject/modify → revision loop

**Research Agent** — `agents/research_agent.py`
- Agentic tool loop with Gemini 2.5 Flash
- Tool 1: `web_search_destination` — SerpAPI Google Search for real-time destination info
- Tool 2: `get_destination_details` — Open-Meteo (weather forecast) + RestCountries API (currency, language, dialing code)
- Produces a structured research report passed to the Planner

**Itinerary Planner Agent** — `agents/planner_agent.py`
- Tool 1: `query_travel_knowledge` — ChromaDB vector store with seeded travel expertise (tips, packing, destination advice)
- Tool 2: `allocate_budget_and_packing` — budget allocator (by trip type) + tailored packing list generator
- Builds a complete day-by-day itinerary with morning/afternoon/evening structure

---

## API Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| `POST` | `/plan` | Submit new travel request → returns `plan_id` |
| `GET` | `/plan/{id}` | Poll status, get research data and draft itinerary |
| `POST` | `/plan/{id}/review` | HITL: approve / reject with feedback / modify |
| `GET` | `/plan/{id}/final` | Retrieve finalized plan (only after approval) |
| `GET` | `/plans` | List all plans and their stages |
| `GET` | `/health` | Health check |
| `GET` | `/` | Web UI (served from `static/index.html`) |
| `GET` | `/docs` | Interactive Swagger UI |

---

## Setup

### 1. Prerequisites
- Python 3.11+
- API keys: Google AI, SerpAPI, LangChain (optional tracing)

### 2. Clone & Install

```bash
git clone <your-repo-url>
cd travel_patched
pip install -r requirements.txt
```

### 3. Configure Environment

```bash
cp .env.example .env
# Edit .env and add your API keys:
```

```env
GOOGLE_API_KEY=your_google_gemini_api_key
LANGCHAIN_API_KEY=your_langchain_api_key        # optional, for tracing
SERP_API_KEY=your_serpapi_key
LANGCHAIN_PROJECT=Langchainproject              # optional
LANGCHAIN_TRACING_V2=true                       # optional
```

**Getting API Keys:**
- **Google AI (Gemini):** https://aistudio.google.com/app/apikey
- **SerpAPI:** https://serpapi.com (2,500 free searches on signup)
- **LangChain Tracing (optional):** https://smith.langchain.com

### 4. Run

```bash
python run.py
# Or:
uvicorn api.main:app --reload --port 8000
```

Open `http://localhost:8000` for the web UI, or `http://localhost:8000/docs` for the API explorer.

---

## Example API Requests

### Submit a travel request

```bash
curl -X POST http://localhost:8000/plan \
  -H "Content-Type: application/json" \
  -d '{
    "destination": "Bali, Indonesia",
    "travel_dates": "August 5-12, 2025 (7 days)",
    "budget_range": "$2500-$3500 USD total",
    "interests": "temples, rice terraces, surfing, local food, yoga",
    "num_travelers": 2
  }'
```

**Response:**
```json
{
  "plan_id": "a1b2c3d4-...",
  "status": "processing",
  "message": "Travel plan is being researched and drafted. Poll GET /plan/{plan_id} for status.",
  "destination": "Bali, Indonesia",
  "created_at": "2025-07-10T10:00:00"
}
```

### Poll for status

```bash
curl http://localhost:8000/plan/a1b2c3d4-...
```

Keep polling until `workflow_stage` becomes `awaiting_review`.

### Approve the plan

```bash
curl -X POST http://localhost:8000/plan/a1b2c3d4-.../review \
  -H "Content-Type: application/json" \
  -d '{"action": "approve"}'
```

### Reject with feedback

```bash
curl -X POST http://localhost:8000/plan/a1b2c3d4-.../review \
  -H "Content-Type: application/json" \
  -d '{
    "action": "reject",
    "feedback": "Day 3 is too packed. Please spread activities across more days and add a morning yoga session."
  }'
```

### Get the final plan

```bash
curl http://localhost:8000/plan/a1b2c3d4-.../final
```

---

## How HITL Works (State Persistence)

The key to HITL across HTTP requests is LangGraph's **MemorySaver** checkpointer with `interrupt_before`:

```python
graph = builder.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["human_review"],   # Pause HERE
)
```

1. `POST /plan` — starts graph execution, which runs until the `human_review` node boundary and pauses. The full workflow state (research data, draft itinerary, messages) is serialized into memory under the plan's `thread_id`.

2. `GET /plan/{id}` — calls `graph.get_state(thread_config)` to read the persisted snapshot without resuming execution.

3. `POST /plan/{id}/review` — calls `graph.update_state(thread_config, {...})` to inject the human's decision, then resumes with `graph.astream(None, thread_config)`.

This is a true pause-and-resume — not a workaround. The graph can sit paused for hours and pick up exactly where it left off.

---

## Design Decisions & Tradeoffs

| Decision | Rationale |
|----------|-----------|
| **MemorySaver over Redis/Postgres** | Keeps the project self-contained and easy to run locally. Production would use `langgraph-checkpoint-postgres` |
| **Gemini 2.5 Flash** | Free tier was generous enough for development; supports tool-calling via LangChain's `bind_tools` |
| **ChromaDB (local)** | No extra service to spin up; pre-seeded with 15 travel knowledge documents for demo purposes |
| **Open-Meteo + RestCountries** | Both free with no API key — makes it easier for anyone to clone and run |
| **Agentic tool loop (not ReAct)** | Simpler and more predictable for structured tool use than a full ReAct loop |
| **asyncio.create_task for workflow** | Agents run in the background so the API can return a 202 immediately; client polls for updates |
| **Client-side text cleaning** | Gemini outputs raw markdown (`**`, `#`, `-`) which looks messy in a plain UI. A `cleanText()` function strips it on the frontend rather than adding post-processing on the backend |

---

## What I'd Improve With More Time

### Switch the LLM

Gemini 2.5 Flash was a practical choice — it's free and fast enough to develop with. But in a real product I'd move to **GPT-4o**. It handles tool calling more consistently, especially in multi-step agentic loops where Gemini occasionally returns content as a list of blocks instead of a plain string (ran into this — had to add a normalisation layer). For something where the output directly affects someone's travel plans, that consistency matters more than saving on API costs.

### Rebuild the Frontend

The current UI is a single HTML file — it works fine for a demo but it's not something I'd ship. Given more time I'd do a proper **React + Vite** frontend with Redux for state management and Tailwind/shadcn for components. The bigger change would be replacing polling with **WebSockets** so you can actually watch the agent work in real time instead of waiting for a page refresh. A map view showing the day-by-day route would also make the itinerary much easier to read at a glance.

### More Tools for the Agents

Right now the agents have four tools between them, and some of the outputs (budget estimates especially) are educated guesses rather than real data. The tools I'd add first:

- **Amadeus or Skyscanner API** — actual flight prices for the requested dates, not approximations
- **Google Places API** — real restaurant ratings and hours instead of generic recommendations
- **Numbeo** — actual cost-of-living data per city so the daily budget breakdown is grounded in reality
- **Visa/entry requirements lookup** — currently the agent just notes "check visa requirements" which isn't very useful

### Production Setup

A few things I'd tackle before putting this in front of real users:

- Replace `MemorySaver` with **`langgraph-checkpoint-postgres`** — right now all plan state lives in memory and disappears if the server restarts
- Add proper **auth** (JWT + OAuth2) so users can have accounts and manage multiple trips
- Move agent execution to a **Celery + Redis** task queue so long-running LLM calls don't block FastAPI workers
- Add retry logic with backoff for all external API calls — SerpAPI and Open-Meteo both have occasional hiccups
- Set up **LangSmith tracing** to be able to debug agent decisions when something goes wrong

---

## Assumptions Made

- **Polling instead of push** — the client polls `GET /plan/{id}` every few seconds to check status. WebSockets would be better but added scope for a take-home.
- **In-memory state only** — `MemorySaver` means all plans are lost on server restart. Fine for a demo, would need Postgres in production.
- **Budget is free-text** — the budget field accepts strings like "$2000-$3000" or "₹150,000". The agent infers the amount with a regex parser rather than enforcing a numeric input. Works most of the time but could break on unusual formats.
- **Day count is estimated** — the number of trip days is parsed from the travel dates string (looking for patterns like "7 days" or "July 10-17"). It's not always perfect; an explicit days field would be cleaner.
- **Shared budget across travelers** — the budget input is a total for the group, not per person. The agent divides it internally but there's no way to set different preferences per traveler.
- **Static knowledge base** — ChromaDB is pre-seeded with fixed travel tips. A real system would pull from live sources like travel advisories and recent reviews.

---

## Project Structure

```
travel_planner/
├── agents/
│   ├── __init__.py
│   ├── state.py           # TravelState TypedDict
│   ├── orchestrator.py    # LangGraph StateGraph + HITL
│   ├── research_agent.py  # Research Agent with tool loop
│   └── planner_agent.py   # Planner Agent with tool loop
├── tools/
│   ├── __init__.py
│   ├── research_tools.py  # web_search + get_destination_details
│   └── planner_tools.py   # query_travel_knowledge + allocate_budget_and_packing
├── api/
│   ├── __init__.py
│   └── main.py            # FastAPI app with all endpoints
├── static/
│   └── index.html         # Web UI
├── chroma_db/             # ChromaDB local persistence
├── run.py                 # Entry point
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🔐 Planned: Authentication & Security

Auth is the next thing I'd add. The plan:

- **JWT tokens** — login endpoint returns a signed token; all `/plan` routes check for `Authorization: Bearer <token>` via a FastAPI `Depends(get_current_user)` guard
- **Per-user plan isolation** — the plan registry scoped by user ID so you can only see your own plans
- **API keys** — for anyone integrating programmatically, long-lived keys managed via a `/auth/keys` endpoint
- **Rate limiting** — per-user throttling with `slowapi` to prevent abuse
- **Refresh token rotation** — short-lived access tokens (15 min) paired with httpOnly refresh tokens for the web session
- **HTTPS** — TLS termination at the load balancer or Let's Encrypt for self-hosted
