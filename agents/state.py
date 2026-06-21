"""
State definitions for the Travel Planner multi-agent system.
"""
from typing import TypedDict, Optional, Annotated, List
from langgraph.graph.message import add_messages


class TravelRequest(TypedDict):
    destination: str
    travel_dates: str
    budget_range: str
    interests: str
    num_travelers: int


class TravelState(TypedDict):
    # Core request
    request: TravelRequest

    # Agent outputs
    research_data: Optional[str]
    draft_itinerary: Optional[str]
    final_plan: Optional[str]

    # Workflow control
    workflow_stage: str          # research | planning | awaiting_review | revision | finalized
    hitl_action: Optional[str]   # approve | reject | modify
    hitl_feedback: Optional[str]
    revision_count: int

    # Error tracking
    error: Optional[str]

    # Messages accumulate via add_messages reducer
    messages: Annotated[list, add_messages]
