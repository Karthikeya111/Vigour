"""
Itinerary Planner Agent — builds a structured day-by-day trip plan using research data.
Uses ChromaDB knowledge base + budget/packing allocator tools.
"""
import re
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from agents.state import TravelState
from tools.planner_tools import query_travel_knowledge, allocate_budget_and_packing


PLANNER_SYSTEM_PROMPT = """You are an expert travel itinerary planner with 20 years of experience 
crafting unforgettable trips. You have access to:
1. query_travel_knowledge — search a knowledge base for expert travel tips, destination advice, packing lists
2. allocate_budget_and_packing — generate a detailed budget breakdown and tailored packing list

Your job is to create a beautiful, practical, day-by-day travel itinerary that:
- Is realistic (accounts for travel time, jet lag on day 1, rest)
- Balances popular attractions with local hidden gems
- Includes morning/afternoon/evening structure each day
- Provides meal recommendations at each meal time
- Includes budget estimates per day
- Notes transport between attractions
- Has contingency suggestions for bad weather
- Reflects the traveler's specific interests and budget

Format the itinerary in a clean, readable markdown structure with clear day headers."""


def _parse_budget_range(budget_range: str) -> float:
    """Extract a numeric budget figure from a range string like '$2000-$3000' or '$5000'."""
    numbers = re.findall(r'\d[\d,]*', budget_range.replace(",", ""))
    if not numbers:
        return 2000.0
    nums = [float(n) for n in numbers]
    return sum(nums) / len(nums)


def _detect_currency(budget_range: str) -> str:
    """Return currency label from budget string. Defaults to USD."""
    b = budget_range.lower()
    if "inr" in b or "₹" in budget_range or "rs." in b or "rupee" in b:
        return "INR (₹)"
    if "eur" in b or "€" in budget_range:
        return "EUR (€)"
    if "gbp" in b or "£" in budget_range:
        return "GBP (£)"
    if "aud" in b:
        return "AUD (A$)"
    if "cad" in b:
        return "CAD (C$)"
    if "jpy" in b or "¥" in budget_range:
        return "JPY (¥)"
    return "USD ($)"


def _estimate_days(travel_dates: str) -> int:
    """Estimate number of trip days from date string."""
    day_match = re.search(r'(\d+)\s*day', travel_dates, re.IGNORECASE)
    if day_match:
        return int(day_match.group(1))
    week_match = re.search(r'(\d+)\s*week', travel_dates, re.IGNORECASE)
    if week_match:
        return int(week_match.group(1)) * 7
    date_parts = re.findall(r'\b(\d{1,2})[/\-](\d{1,2})(?:[/\-](\d{2,4}))?\b', travel_dates)
    if len(date_parts) >= 2:
        try:
            d1 = int(date_parts[0][1])
            d2 = int(date_parts[1][1])
            diff = abs(d2 - d1)
            return max(1, diff)
        except Exception:
            pass
    return 7  # default


def planner_agent(state: TravelState) -> dict:
    """Itinerary planner agent node."""
    req = state["request"]
    destination = req["destination"]
    travel_dates = req["travel_dates"]
    budget_range = req["budget_range"]
    interests = req["interests"]
    num_travelers = req["num_travelers"]
    research_data = state.get("research_data", "")
    hitl_feedback = state.get("hitl_feedback", "")
    revision_count = state.get("revision_count", 0)

    total_budget = _parse_budget_range(budget_range)
    num_days = _estimate_days(travel_dates)
    currency = _detect_currency(budget_range)

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.5)
    tools = [query_travel_knowledge, allocate_budget_and_packing]
    llm_with_tools = llm.bind_tools(tools)

    # Determine trip type from interests
    interests_lower = interests.lower()
    if any(w in interests_lower for w in ["beach", "ocean", "sea", "surf", "snorkel"]):
        trip_type = "beach"
    elif any(w in interests_lower for w in ["hike", "trek", "mountain", "climb", "nature"]):
        trip_type = "mountain"
    elif any(w in interests_lower for w in ["adventure", "extreme", "sport", "bungee"]):
        trip_type = "adventure"
    else:
        trip_type = "city"

    revision_note = ""
    if revision_count > 0 and hitl_feedback:
        revision_note = f"\n\n⚠️ REVISION REQUEST (Attempt #{revision_count}):\nThe traveler reviewed the previous plan and gave this feedback:\n{hitl_feedback}\n\nPlease address all feedback points carefully."

    user_msg = f"""Create a complete travel itinerary using the research and tools.

TRAVEL REQUEST:
- Destination: {destination}
- Dates: {travel_dates} ({num_days} days estimated)
- Budget: {budget_range} — show all costs in {currency}
- Travelers: {num_travelers} person(s)
- Interests: {interests}
- Trip Type: {trip_type}
{revision_note}

RESEARCH DATA:
{research_data}

STEPS:
1. Call query_travel_knowledge for "{destination} tips {interests}"
2. Call allocate_budget_and_packing for destination="{destination}", num_days={num_days}, num_travelers={num_travelers}, total_budget_usd={total_budget}, trip_type="{trip_type}"
3. Write the complete day-by-day itinerary using the tool results

The itinerary must include:
- Day-by-day plan (morning/afternoon/evening)
- Meal recommendations
- Daily cost estimates in {currency}
- Transport tips
- Budget breakdown and packing list from the tools"""

    messages = [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(content=user_msg),
    ]

    # Agentic tool loop — stop as soon as model writes text (no duplicate call)
    for _ in range(4):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            # Model finished tools and wrote the itinerary.
            # Gemini 2.5 Flash thinking mode may return content as a list of blocks.
            content = response.content
            if isinstance(content, list):
                draft_itinerary = "\n".join(
                    block.get("text", "") if isinstance(block, dict) else str(block)
                    for block in content
                    if not (isinstance(block, dict) and block.get("type") == "thinking")
                ).strip()
            else:
                draft_itinerary = content
            break

        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_id = tool_call["id"]

            if tool_name == "query_travel_knowledge":
                result = query_travel_knowledge.invoke(tool_args)
            elif tool_name == "allocate_budget_and_packing":
                result = allocate_budget_and_packing.invoke(tool_args)
            else:
                result = f"Unknown tool: {tool_name}"

            messages.append(ToolMessage(content=str(result), tool_call_id=tool_id))
    else:
        # Loop exhausted — grab last text content as fallback
        draft_itinerary = next(
            (
                "\n".join(
                    b.get("text", "") if isinstance(b, dict) else str(b)
                    for b in m.content
                    if not (isinstance(b, dict) and b.get("type") == "thinking")
                ).strip()
                if isinstance(m.content, list)
                else m.content
                for m in reversed(messages)
                if hasattr(m, "content") and m.content and len(str(m.content)) > 50
            ),
            "Could not generate itinerary. Please try again."
        )

    return {
        "draft_itinerary": draft_itinerary,
        "workflow_stage": "awaiting_review",
        "revision_count": revision_count + (1 if revision_count > 0 else 0),
        "messages": [HumanMessage(content=f"[Draft itinerary created for {destination}]")],
    }
