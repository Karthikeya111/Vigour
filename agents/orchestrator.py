"""
LangGraph Orchestrator — the state machine that manages the full travel planning workflow.

Workflow stages:
  START → research → planning → awaiting_review (INTERRUPT) → [approve → finalize] OR [reject/modify → planning]
"""
import os
from typing import Literal
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

from agents.state import TravelState
from agents.research_agent import research_agent
from agents.planner_agent import planner_agent, _detect_currency


# ── Finalizer node ─────────────────────────────────────────────────────────────

def finalize_plan(state: TravelState) -> dict:
    """Produces the polished final travel plan after human approval."""
    req = state["request"]
    draft = state.get("draft_itinerary", "")
    hitl_feedback = state.get("hitl_feedback", "")
    currency = _detect_currency(req.get("budget_range", ""))

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)

    modify_note = ""
    if hitl_feedback and state.get("hitl_action") == "modify":
        modify_note = f"\n\nThe traveler requested these modifications:\n{hitl_feedback}\nPlease incorporate them."

    prompt = f"""The traveler approved this itinerary. Produce the final polished version.
{modify_note}

DRAFT ITINERARY:
{draft}

Keep all costs in {currency}. Add a warm intro, a daily summary table at the top, and a closing note. Keep formatting clean."""

    response = llm.invoke([HumanMessage(content=prompt)])
    content = response.content
    if isinstance(content, list):
        content = "\n".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
            if not (isinstance(block, dict) and block.get("type") == "thinking")
        ).strip()
    return {
        "final_plan": content,
        "workflow_stage": "finalized",
        "messages": [HumanMessage(content="[Final plan generated — workflow complete]")],
    }


# ── HITL node (interrupt point) ────────────────────────────────────────────────

def human_review(state: TravelState) -> dict:
    """
    This node is the HITL interrupt point.
    LangGraph will pause here and wait for external input via the checkpoint system.
    The planner sets "awaiting_review" before the pause, and the API sets "finalizing"
    or "revision" when it resumes, so this node must not overwrite the stage.
    """
    return {}


# ── Routing logic ──────────────────────────────────────────────────────────────

def route_after_review(state: TravelState) -> Literal["finalize", "revise", "review"]:
    """Route based on HITL decision."""
    action = state.get("hitl_action")
    if action == "approve":
        return "finalize"
    elif action in ("reject", "modify"):
        return "revise"
    else:
        # Still awaiting — stay at review (shouldn't happen in normal flow)
        return "review"


def route_initial(state: TravelState) -> Literal["research"]:
    """Always start with research."""
    return "research"


# ── Build graph ────────────────────────────────────────────────────────────────

def build_graph():
    """Construct and compile the LangGraph StateGraph with MemorySaver checkpointer."""
    checkpointer = MemorySaver()

    builder = StateGraph(TravelState)

    # Add nodes
    builder.add_node("research", research_agent)
    builder.add_node("planning", planner_agent)
    builder.add_node("human_review", human_review)
    builder.add_node("finalize", finalize_plan)

    # Edges
    builder.add_edge(START, "research")
    builder.add_edge("research", "planning")
    builder.add_edge("planning", "human_review")

    # Conditional routing after review
    builder.add_conditional_edges(
        "human_review",
        route_after_review,
        {
            "finalize": "finalize",
            "revise": "planning",
            "review": "human_review",
        },
    )
    builder.add_edge("finalize", END)

    # Compile with interrupt BEFORE human_review so workflow pauses there
    graph = builder.compile(
        checkpointer=checkpointer,
        interrupt_before=["human_review"],
    )
    return graph


# Singleton graph instance
_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph
