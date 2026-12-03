# AI Travel Planner

[![CI](https://github.com/Karthikeya111/Vigour/actions/workflows/ci.yml/badge.svg)](https://github.com/Karthikeya111/Vigour/actions/workflows/ci.yml)

A multi-agent travel planner that **stops and waits for a human** before it finalizes anything. One agent researches the destination, a second writes a day-by-day itinerary, and the workflow then pauses until you approve it or send it back with feedback.

Built with LangGraph, FastAPI, Gemini 2.5 Flash and ChromaDB.

```mermaid
flowchart LR
    U[POST /plan] --> R[Research agent]
    R --> P[Planner agent]
    P --> H{Human review}
    H -- approve --> F[Finalize]
    H -- "reject / modify (max 3)" --> P
    F --> O[GET final plan]
    R -.-> T1[Web search: SerpAPI]
    R -.-> T2[Weather and country data]
    P -.-> T3[Travel tips: ChromaDB]
    P -.-> T4[Budget and packing]
```

## What it demonstrates

- **Pause and resume across HTTP requests.** LangGraph's `interrupt_before` and a checkpointer hold the full state between the draft and your review.
- **Tool-calling agents** with bounded loops, so a confused model can't call tools forever.
- **Retrieval** over a small ChromaDB knowledge base of travel tips.
- **Tests without an API key.** The suite runs the real graph and API with only the LLM faked.

## Run it

Needs Python 3.11+, a [Gemini API key](https://aistudio.google.com/apikey) and a [SerpAPI key](https://serpapi.com) for live search.

```bash
git clone https://github.com/Karthikeya111/Vigour.git
cd Vigour
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                # then add your keys
python run.py
```

Open http://localhost:8000 for the web UI or http://localhost:8000/docs for the API.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/plan` | Start a plan, returns `plan_id` |
| `GET` | `/plan/{id}` | Current stage, research and draft |
| `POST` | `/plan/{id}/review` | `approve`, or `reject` / `modify` with feedback |
| `GET` | `/plan/{id}/final` | Final plan, only after approval |
| `GET` | `/plans` | All plans and their stages |

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

They cover the approve path, the revision loop and its limit, input validation, and the budget and date parsing.

## Design choices and limits

| Choice | Why | Limit |
|---|---|---|
| In-memory checkpointer | Runs locally with no database | Plans are lost on restart; production would use the Postgres checkpointer |
| Background task and polling | `POST /plan` returns at once | WebSockets would show progress live |
| Free-text budget and dates | Easy to fill in | Parsed with regex, so unusual formats fall back to defaults |
| Gemini 2.5 Flash | Tool calling at low cost | Sometimes returns content as blocks, so responses are normalized |

There is no authentication, so run it locally rather than exposing it to the internet.

A more detailed diagram is in [docs/architecture.png](docs/architecture.png).
