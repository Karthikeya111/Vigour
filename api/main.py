"""
FastAPI application for the AI Travel Planner.
Endpoints:
  POST /plan             — submit new travel request
  GET  /plan/{id}        — get plan status and draft
  POST /plan/{id}/review — submit HITL feedback (approve/reject/modify)
  GET  /plan/{id}/final  — get finalized plan (only after approval)
"""
import os
import uuid
import asyncio
from datetime import datetime
from typing import Optional, Literal
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

from agents.orchestrator import get_graph
from agents.state import TravelRequest, TravelState


def _extract_text(value) -> Optional[str]:
    """Safely extract a plain string from a state field.

    Gemini 2.5 Flash with thinking enabled returns content as a list of blocks
    like [{'type': 'thinking', ...}, {'type': 'text', 'text': '...'}] instead
    of a plain string. This normalises both cases to a simple string.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for block in value:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts).strip() or None
    return str(value)

# ── Pydantic models ────────────────────────────────────────────────────────────

class TravelRequestInput(BaseModel):
    destination: str = Field(..., example="Tokyo, Japan", description="Travel destination")
    travel_dates: str = Field(..., example="July 10-17, 2025 (7 days)", description="Travel dates or duration")
    budget_range: str = Field(..., example="$3000-$4000 USD total", description="Total budget range")
    interests: str = Field(..., example="food, temples, anime, hiking", description="Traveler interests")
    num_travelers: int = Field(..., ge=1, le=20, example=2, description="Number of travelers")


class ReviewInput(BaseModel):
    action: Literal["approve", "reject", "modify"] = Field(..., description="Review action")
    feedback: Optional[str] = Field(None, description="Feedback for reject/modify actions")


class PlanStatusResponse(BaseModel):
    plan_id: str
    workflow_stage: str
    destination: str
    travel_dates: str
    created_at: str
    research_data: Optional[str]
    draft_itinerary: Optional[str]
    revision_count: int
    hitl_action: Optional[str]
    message: str


class FinalPlanResponse(BaseModel):
    plan_id: str
    destination: str
    final_plan: str
    approved_at: str


# A traveler can send a draft back this many times before they must approve it.
MAX_REVISIONS = 3


# ── In-memory plan registry ────────────────────────────────────────────────────
# Maps plan_id -> metadata (created_at, thread_config, etc.)
plan_registry: dict[str, dict] = {}


# ── App setup ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up the graph on startup
    get_graph()
    yield

app = FastAPI(
    title="AI Travel Planner",
    description="Multi-agent travel planning system with human-in-the-loop approval",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Serve frontend ─────────────────────────────────────────────────────────────
static_dir = os.path.join(os.path.dirname(__file__), "..", "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/", include_in_schema=False)
async def root():
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "AI Travel Planner API", "docs": "/docs"}


# ── POST /plan — submit new travel request ─────────────────────────────────────

@app.post("/plan", status_code=202)
async def create_plan(body: TravelRequestInput):
    """Submit a new travel request. Kicks off the LangGraph workflow asynchronously."""
    plan_id = str(uuid.uuid4())
    thread_config = {"configurable": {"thread_id": plan_id}}

    travel_request: TravelRequest = {
        "destination": body.destination,
        "travel_dates": body.travel_dates,
        "budget_range": body.budget_range,
        "interests": body.interests,
        "num_travelers": body.num_travelers,
    }

    initial_state: TravelState = {
        "request": travel_request,
        "research_data": None,
        "draft_itinerary": None,
        "final_plan": None,
        "workflow_stage": "research",
        "hitl_action": None,
        "hitl_feedback": None,
        "revision_count": 0,
        "error": None,
        "messages": [],
    }

    plan_registry[plan_id] = {
        "created_at": datetime.utcnow().isoformat(),
        "thread_config": thread_config,
        "destination": body.destination,
        "travel_dates": body.travel_dates,
        "approved_at": None,
    }

    # Run graph in background until the interrupt
    async def run_until_interrupt():
        graph = get_graph()
        try:
            async for _ in graph.astream(initial_state, thread_config, stream_mode="values"):
                pass
        except Exception as e:
            # Store error in checkpoint state
            try:
                state = graph.get_state(thread_config)
                graph.update_state(thread_config, {"error": str(e), "workflow_stage": "error"})
            except Exception:
                pass

    asyncio.create_task(run_until_interrupt())

    return {
        "plan_id": plan_id,
        "status": "processing",
        "message": "Travel plan is being researched and drafted. Poll GET /plan/{plan_id} for status.",
        "destination": body.destination,
        "created_at": plan_registry[plan_id]["created_at"],
    }


# ── GET /plan/{id} — get current status and draft ─────────────────────────────

@app.get("/plan/{plan_id}", response_model=PlanStatusResponse)
async def get_plan_status(plan_id: str):
    """Get the current status and draft itinerary for a plan."""
    if plan_id not in plan_registry:
        raise HTTPException(status_code=404, detail=f"Plan '{plan_id}' not found.")

    meta = plan_registry[plan_id]
    graph = get_graph()
    thread_config = meta["thread_config"]

    try:
        snapshot = graph.get_state(thread_config)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve plan state: {str(e)}")

    if not snapshot or not snapshot.values:
        return PlanStatusResponse(
            plan_id=plan_id,
            workflow_stage="processing",
            destination=meta["destination"],
            travel_dates=meta["travel_dates"],
            created_at=meta["created_at"],
            research_data=None,
            draft_itinerary=None,
            revision_count=0,
            hitl_action=None,
            message="Your plan is being processed. Research and itinerary drafting in progress...",
        )

    state = snapshot.values
    stage = state.get("workflow_stage", "processing")
    revision_count = state.get("revision_count", 0)

    stage_messages = {
        "research": "🔍 Researching your destination...",
        "planning": "📋 Building your day-by-day itinerary...",
        "awaiting_review": "✅ Your draft itinerary is ready for review! Use POST /plan/{id}/review to approve, reject, or modify.",
        "revision": "🔄 Revising itinerary based on your feedback...",
        "finalizing": "⚙️ Generating your final polished travel plan…",
        "finalized": "🎉 Your travel plan is finalized! Use GET /plan/{id}/final to download.",
        "error": f"❌ An error occurred: {state.get('error', 'Unknown error')}",
        "processing": "⏳ Initializing your travel planning session...",
    }

    return PlanStatusResponse(
        plan_id=plan_id,
        workflow_stage=stage,
        destination=meta["destination"],
        travel_dates=meta["travel_dates"],
        created_at=meta["created_at"],
        research_data=_extract_text(state.get("research_data")),
        draft_itinerary=_extract_text(state.get("draft_itinerary")),
        revision_count=revision_count,
        hitl_action=state.get("hitl_action"),
        message=stage_messages.get(stage, f"Stage: {stage}"),
    )


# ── POST /plan/{id}/review — HITL feedback ─────────────────────────────────────

@app.post("/plan/{plan_id}/review", status_code=202)
async def submit_review(plan_id: str, body: ReviewInput):
    """Submit human-in-the-loop review: approve, reject with feedback, or modify."""
    if plan_id not in plan_registry:
        raise HTTPException(status_code=404, detail=f"Plan '{plan_id}' not found.")

    if body.action in ("reject", "modify") and not body.feedback:
        raise HTTPException(
            status_code=422,
            detail=f"'feedback' is required when action is '{body.action}'."
        )

    meta = plan_registry[plan_id]
    graph = get_graph()
    thread_config = meta["thread_config"]

    try:
        snapshot = graph.get_state(thread_config)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve plan state: {str(e)}")

    if not snapshot or not snapshot.values:
        raise HTTPException(status_code=409, detail="Plan is still processing. Please wait until status is 'awaiting_review'.")

    current_stage = snapshot.values.get("workflow_stage", "")
    if current_stage in ("finalized", "finalizing"):
        raise HTTPException(status_code=409, detail="Plan is already finalized or being finalized.")
    if current_stage not in ("awaiting_review",):
        raise HTTPException(
            status_code=409,
            detail=f"Plan is not ready for review (current stage: '{current_stage}'). Wait until stage is 'awaiting_review'."
        )

    # Inject HITL decision into state
    # On approve, immediately move to 'finalizing' so polling stops showing review buttons
    current_revision_count = snapshot.values.get("revision_count", 0)
    if body.action != "approve" and current_revision_count >= MAX_REVISIONS:
        raise HTTPException(
            status_code=409,
            detail=f"Revision limit reached ({MAX_REVISIONS}). Approve the current draft or start a new plan.",
        )
    next_stage = "finalizing" if body.action == "approve" else "revision"
    update_payload = {
        "hitl_action": body.action,
        "hitl_feedback": body.feedback or "",
        "workflow_stage": next_stage,
        "revision_count": current_revision_count + (1 if body.action in ("reject", "modify") else 0),
    }
    graph.update_state(thread_config, update_payload)

    if body.action == "approve":
        meta["approved_at"] = datetime.utcnow().isoformat()

    # Resume graph execution
    async def resume_graph():
        try:
            async for _ in graph.astream(None, thread_config, stream_mode="values"):
                pass
        except Exception as e:
            try:
                graph.update_state(thread_config, {"error": str(e), "workflow_stage": "error"})
            except Exception:
                pass

    asyncio.create_task(resume_graph())

    messages = {
        "approve": "✅ Plan approved! Generating your final polished itinerary...",
        "reject": "🔄 Feedback received. Revising your itinerary...",
        "modify": "✏️ Modifications noted. Updating your itinerary...",
    }

    return {
        "plan_id": plan_id,
        "action": body.action,
        "message": messages[body.action],
        "feedback": body.feedback,
    }


# ── GET /plan/{id}/final — retrieve finalized plan ────────────────────────────

@app.get("/plan/{plan_id}/final", response_model=FinalPlanResponse)
async def get_final_plan(plan_id: str):
    """Retrieve the finalized travel plan. Only available after approval."""
    if plan_id not in plan_registry:
        raise HTTPException(status_code=404, detail=f"Plan '{plan_id}' not found.")

    meta = plan_registry[plan_id]
    graph = get_graph()
    thread_config = meta["thread_config"]

    try:
        snapshot = graph.get_state(thread_config)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve plan state: {str(e)}")

    if not snapshot or not snapshot.values:
        raise HTTPException(status_code=409, detail="Plan is still processing.")

    state = snapshot.values
    if state.get("workflow_stage") != "finalized":
        stage = state.get("workflow_stage", "unknown")
        raise HTTPException(
            status_code=409,
            detail=f"Plan is not yet finalized (current stage: '{stage}'). Use POST /plan/{plan_id}/review to approve first."
        )

    final_plan = _extract_text(state.get("final_plan"))
    if not final_plan:
        raise HTTPException(status_code=500, detail="Final plan content is missing. Please try again.")

    return FinalPlanResponse(
        plan_id=plan_id,
        destination=meta["destination"],
        final_plan=final_plan,
        approved_at=meta.get("approved_at") or datetime.utcnow().isoformat(),
    )


# ── GET /plans — list all plans (bonus endpoint) ──────────────────────────────

@app.get("/plans")
async def list_plans():
    """List all travel plans and their current stages."""
    graph = get_graph()
    result = []
    for plan_id, meta in plan_registry.items():
        try:
            snapshot = graph.get_state(meta["thread_config"])
            stage = snapshot.values.get("workflow_stage", "processing") if snapshot and snapshot.values else "processing"
        except Exception:
            stage = "unknown"
        result.append({
            "plan_id": plan_id,
            "destination": meta["destination"],
            "travel_dates": meta["travel_dates"],
            "workflow_stage": stage,
            "created_at": meta["created_at"],
        })
    return {"plans": result, "total": len(result)}


# ── Health check ───────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "AI Travel Planner", "version": "1.0.0"}
